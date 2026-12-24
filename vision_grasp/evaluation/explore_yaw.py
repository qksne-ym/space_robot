"""Offline yaw3 diagnosis at the first seed-0 planning request. No policy changes.

The expanded grid is diagnostic only. All controller constraints and Preview
checks are unchanged. A branch that passes the preview still requires a real
closed-loop trial and a verified six-pad hold to count as a grasp.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from vision_grasp.config.settings import ROOT
from vision_grasp.estimation.adaptive_filter import AdaptiveFilter
from vision_grasp.estimation.uncertainty import budget, ready
from vision_grasp.evaluation.campaign import cases
from vision_grasp.perception.pipeline import Stream
from vision_grasp.planning.grasp_planner import goals
from vision_grasp.planning.intercept_optimizer import LEAD, search
from vision_grasp.planning.reachability import Option, Preview, Quintic, Schedule
from vision_grasp.sim.world import World

TURNS = (2.6, 3., 3.4, 3.8, 4.2, 4.70, 5.25, 5.40)
DISTANCES = (.110, .125, .140, .145, .150, .180)
MATCHES = (.85, 1.30, 1.65, 1.90, 2.35, 3.20)
APPROACHES = (1.35, 2.10, 2.95, 3.40, 4.90, 9.055825)
RECORD = ROOT / 'vision_grasp/results/v2/examples/yaw3/observations.jsonl'
OUT = ROOT / 'vision_grasp/results/v2/yaw_exploration.json'


def snapshot(record, noiseless=False):
    cfg = replace(cases(True)['yaw3'], seed=0)
    if noiseless:
        cfg = replace(cfg, pos_std=0., rot_std=0.)
    replay = record is not None
    if replay:
        cfg = replace(cfg, mode='replay', replay=str(record))
    world = World(cfg)
    pv = Preview(world.m)
    stream = Stream(cfg, world.m)
    stream.receiver.filter = AdaptiveFilter()
    messages = []
    ingest = stream.receiver.ingest

    def remember(msg, t):
        messages.append(dict(msg, arrival_ns=round(t*1e9)))
        return ingest(msg, t)

    stream.receiver.ingest = remember
    try:
        for _ in range(round(2. / cfg.sample_s)):
            obs = world.sense()
            stream.capture(world, obs)
            est = stream.update(obs)
            if est is not None and est.age <= cfg.stale and ready(est):
                break
            # Same commands as SEARCH while waiting for the first estimate.
            world.advance(obs.qpos[pv.ik.qi], np.zeros(6))
        else:
            raise RuntimeError('No planning-ready observations')
    finally:
        stream.close()
    canonical = json.dumps(messages, sort_keys=True, separators=(',', ':')).encode()
    info = dict(mode='replayed' if replay else 'regenerated mock', seed=cfg.seed,
                position_std_mm=cfg.pos_std*1e3, attitude_std_deg=float(np.rad2deg(cfg.rot_std)),
                frames=len(messages), accepted=est.count, ready_s=round(obs.time, 6),
                frames_sha256=hashlib.sha256(canonical).hexdigest(),
                last_exposure_s=round(messages[-1]['capture_ns']*1e-9, 6),
                v_mm_s=(1000*est.v).round(6).tolist(),
                omega_deg_s=np.rad2deg(est.omega).round(6).tolist())
    return cfg, pv, obs, est, info


def rejected_at(option):
    n = len(option.nodes)
    if not n:
        return 'turn'
    if n <= 5:
        return 'match and sync'
    if n <= 12:
        return 'approach'
    if n <= 14:
        return 'closure'
    return 'hold'


def mobility(option, reason):
    checks = (('sigma', reason == 'future mobility' and option.sigma < .008), ('rate', option.speed > 1.53),
              ('acceleration', option.acceleration > 4.95), ('margin', option.margin < .04))
    return '+'.join(key for key, exceeded in checks if exceeded)


def expanded(cfg, pv, obs, est):
    """Count full (schedule, depth, initial IK seed) tuples exactly once."""
    ik = pv.ik
    q = obs.qpos[ik.qi]
    seeds = list(ik.seeds(q))
    multiplicity = len(MATCHES)*len(APPROACHES)
    failures, phase, limits, by_turn = Counter(), Counter(), Counter(), {}
    stage_causes = Counter()
    survivors = []
    furthest = {}
    calls = 0
    unique_turn_pass = 0
    for turn in TURNS:
        seen = Counter()
        for dist in DISTANCES:
            pos, axis = goals(est, dist, LEAD+turn)[:2]
            for label, seed in seeds:
                # A turn IK solution is independent of all later durations.
                solution = ik.solve(obs.qpos, seed, pos, axis)
                if solution is None:
                    failures['turn IK'] += multiplicity
                    phase['turn IK'] += multiplicity
                    continue
                unique_turn_pass += 1
                path = Quintic(obs.time+LEAD, turn, q, solution.q, obs.qvel[ik.vi])
                # Turn bounds and turn-path clearance cannot depend on the
                # remaining match/approach durations. Carry an identical
                # rejection across this turn's remaining schedule tuples.
                turn_failure = None
                for match in MATCHES:
                    for app in APPROACHES:
                        if turn_failure is not None:
                            reason, bound = turn_failure
                            failures[reason] += 1
                            phase['turn'] += 1
                            seen['turn'] += 1
                            stage_causes['turn/' + reason] += 1
                            if bound:
                                limits[bound] += 1
                            continue
                        tm = Schedule(turn, match, app)
                        risk = max(budget(est, cfg.depth, LEAD+tm.close))
                        opt = Option(label, tm, dist, path, risk)
                        opt.sigma, opt.margin = solution.sigma, solution.margin
                        pv.rejected.clear()
                        calls += 1
                        if pv.screen(obs.qpos, est, LEAD, opt, cfg.hold, cfg.depth):
                            survivors.append(opt)
                            seen['passed'] += 1
                            continue
                        reason, = pv.rejected
                        failures[reason] += 1
                        stage = rejected_at(opt)
                        phase[stage] += 1
                        seen[stage] += 1
                        stage_causes[stage + '/' + reason] += 1
                        bound = None
                        if reason in ('turn bounds', 'future mobility'):
                            bound = reason + '/' + mobility(opt, reason)
                            limits[bound] += 1
                        if stage == 'turn':
                            turn_failure = reason, bound
                        n = len(opt.nodes)
                        if n > furthest.get('verified_nodes', 0):
                            furthest = dict(verified_nodes=n, first_failed_stage=stage,
                                first_failure=reason, last_verified_s=round(obs.time+LEAD+opt.nodes[-1][0], 5),
                                turn_s=turn, distance_m=dist, match_s=match, approach_s=app, seed=label,
                                nominal_close_s=round(obs.time+LEAD+tm.close, 5))
        by_turn[str(turn)] = dict(seen)
        print(f'turn={turn} s, evaluated {calls} after turn IK, passed {len(survivors)}', flush=True)

    displacement_count = len(TURNS)*len(DISTANCES)*len(seeds)
    total = displacement_count*multiplicity
    assert sum(stage_causes.values()) + len(survivors) == unique_turn_pass*multiplicity
    assert sum(failures.values()) + len(survivors) == total
    assert sum(phase.values()) + len(survivors) == total
    remaining = total
    passed = {}
    for stage in ('turn IK', 'turn', 'match and sync', 'approach', 'closure', 'hold'):
        remaining -= phase[stage]
        passed[stage] = remaining
    dyn_rejections = Counter()
    finalists = []
    # Bound dynamics work if a future model produces many feasible solutions.
    verify = sorted(survivors, key=lambda opt: opt.cost)[:24]
    for opt in verify:
        pv.rejected.clear()
        if pv.dynamics(obs, est, LEAD, opt, cfg.depth):
            finalists.append(opt.report())
        else:
            dyn_rejections.update(pv.rejected)
    close_range = [round(obs.time+LEAD+Schedule(t, m, a).close, 6)
                   for t, m, a in ((min(TURNS), min(MATCHES), min(APPROACHES)),
                                   (max(TURNS), max(MATCHES), max(APPROACHES)))]
    return dict(grid=dict(turn_s=TURNS, turn_depth_m=DISTANCES, match_s=MATCHES,
                          approach_s=APPROACHES, ik_seeds=[name for name, _ in seeds],
                          absolute_nominal_close_range_s=close_range),
                unique_turn_ik=dict(attempts=displacement_count, passed=unique_turn_pass),
                combinations=total, passed_through_stage=passed,
                first_failure=dict(failures), failed_at_stage=dict(phase),
                preview_screen_calls=calls, failure_details_after_ik=dict(stage_causes),
                limit_combinations=dict(limits), failures_by_turn_after_ik=by_turn,
                furthest_failed_example=furthest,
                dynamics=dict(tested=len(verify), rejected=dict(dyn_rejections),
                              passed=len(finalists), examples=finalists[:2]))


def endpoint_probe(cfg, pv, obs, est):
    """Relax only the path requirement, retaining IK joint limits and the estimate."""
    ik = pv.ik
    seeds = list(ik.seeds(obs.qpos[ik.qi], random_count=10))
    points = []
    for t in np.arange(2., 30.1, 1.):
        x, z = goals(est, cfg.depth, t-obs.time)[:2]
        valid = []
        for _, seed in seeds:
            s = ik.solve(obs.qpos, seed, x, z)
            if s is not None:
                valid.append(s.sigma)
        points.append([float(t), len(valid), round(max(valid), 6) if valid else None])
    return dict(description='Independent dual IK only, fixed base, no path, collision, rate or hold check',
                seeds_per_time=len(seeds), columns=['absolute_s','solved','best_sigma'], points=points)


def noiseless_control():
    # Same sampling frequency and delivery delay. Even this counterfactual
    # uses only observations, no simulated target states enter the planner.
    cfg, pv, obs, est, info = snapshot(None, noiseless=True)
    _, official = search(pv, obs, est, LEAD, cfg.hold, cfg.depth)
    official.pop('computation_ms')
    print('Noiseless diagnostic', info, official, flush=True)
    return dict(sensor=info, formal_first_request=official,
                expanded=expanded(cfg, pv, obs, est), relaxed_endpoints=endpoint_probe(cfg, pv, obs, est))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--observations', type=Path, default=RECORD if RECORD.exists() else None)
    p.add_argument('--regenerate', action='store_true', help='regenerate the same V2 mock sensor stream')
    p.add_argument('--out', type=Path, default=OUT)
    args = p.parse_args()
    start = perf_counter()
    cfg, pv, obs, est, info = snapshot(None if args.regenerate else args.observations)
    _, official = search(pv, obs, est, LEAD, cfg.hold, cfg.depth)
    official.pop('computation_ms')
    print(info, official, flush=True)
    result = dict(case='yaw3', sensor=info, planning_slot_s=LEAD, hold_s=cfg.hold,
                  closure_allowance_s=1., depth_m=cfg.depth, formal_first_request=official,
                  expanded=expanded(cfg, pv, obs, est), relaxed_endpoints=endpoint_probe(cfg, pv, obs, est),
                  noiseless_control=noiseless_control(), wall_s=round(perf_counter()-start, 3))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(args.out, result['wall_s'])


if __name__ == '__main__':
    main()
