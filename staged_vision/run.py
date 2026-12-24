"""Run staged visual feedback with the original floating plant and V2 evaluator."""

import csv
import gc
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from vision_grasp.config.settings import Config
from vision_grasp.evaluation.metrics import Score, distribution
from vision_grasp.planning.collision import CollisionGuard
from vision_grasp.sim.camera import load_model
from vision_grasp.sim.extended import enable_extended
from vision_grasp.sim.world import World, open_bridge

from .phases import Phase, StagedGrasp, choose, geometry
from .stream import StagedStream


class PhaseLog:
    """Use only estimated target pose and arm proprioception for stage selection."""

    def __init__(self, file=None):
        self.phase = Phase.WAIT
        self.events = []
        self.writer = csv.writer(file) if file else None
        self.rows = []
        if self.writer:
            self.writer.writerow(
                [
                    "time_s",
                    "stage",
                    "phase",
                    "age_ms",
                    "streak",
                    "left_mm",
                    "right_mm",
                    "left_axial_mm",
                    "right_axial_mm",
                    "left_lateral_mm",
                    "right_lateral_mm",
                    "depth_mm",
                    "feed_fraction",
                    "tilt_deg",
                    "relative_mm_s",
                    "pads_loaded",
                ]
            )

    def update(self, obs, policy, est, verbose):
        relative = geometry(policy.arms.x, est.p, est.R) if est is not None else None
        reliable = est is not None and est.streak >= 2 and est.age <= policy.cfg.stale
        phase = choose(policy.stage, relative, reliable)
        if policy.stage == "DONE":
            phase = self.phase
        if not self.events or phase != self.phase:
            self.phase = phase
            self.events.append(dict(t=round(obs.time, 6), phase=phase, stage=policy.stage))
            if verbose:
                print(f"{obs.time:7.3f} s  {phase:8s}  {policy.stage}", flush=True)
        if self.writer:
            distances = [None] * 6
            if relative is not None:
                distances = 1000 * np.concatenate(
                    (relative.distance, relative.axial, relative.lateral)
                )
            app = policy.approach
            approaching = policy.stage == "APPROACH"
            self.rows.append(
                [
                    round(obs.time, 6),
                    policy.stage,
                    phase,
                    1e3 * est.age if est else None,
                    est.streak if est else 0,
                    *distances,
                    1e3 * policy.depth,
                    app.alpha if approaching else None,
                    np.rad2deg(app.tilt) if approaching else None,
                    1e3 * app.relative if approaching else None,
                    int((obs.touch.load >= policy.cfg.min_force).sum()),
                ]
            )


def run(cfg: Config, *, panel_only=False, verbose=False):
    """A single closed loop. Wall-clock scheduling is reserved for external vision."""
    cfg.verify()
    if cfg.mode not in ("image", "zmq", "replay") or not cfg.extended:
        raise ValueError("Use image, zmq or replay with extended collisions")
    if cfg.mode == "zmq" and not cfg.realtime:
        raise ValueError("External vision requires realtime pacing")
    if cfg.occlusions and cfg.mode != "image":
        raise ValueError("RGB-D blackout is available only in image mode")
    model = enable_extended(load_model())
    world = World(cfg, model)
    judge = Score(world)
    directory = Path(cfg.out)
    with ExitStack() as stack:
        bridge = stack.enter_context(open_bridge(model))
        policy = StagedGrasp(cfg, model, bridge, CollisionGuard(model), "full")
        stack.callback(policy.close)
        stream = StagedStream(cfg, model, panel_only)
        stack.callback(stream.close)
        phases = PhaseLog(
            stack.enter_context((directory / "phases.csv").open("w", encoding="utf-8", newline=""))
            if cfg.detail
            else None
        )
        acquisition, ticks, lateness = [], [], []
        if cfg.realtime and gc.isenabled():
            # Avoid an unbounded cyclic collection inside the timed section.
            # The episode has a fixed timeout and refcounting stays active.
            gc.collect()
            gc.disable()
            stack.callback(gc.enable)
        start = time.perf_counter()
        limit = round(cfg.timeout / cfg.sample_s)
        for i in range(limit + 1):
            tick = time.perf_counter()
            obs = world.sense()
            # This is the latest completed control decision before exposure.
            stream.phases.append((round(obs.time * 1e9), phases.phase))
            before = time.perf_counter()
            stream.capture(world, obs)
            acquisition.append(time.perf_counter() - before)
            est = stream.update(obs)
            n = len(policy.plan.elapsed)
            arm, hand = policy.tick(obs, est)
            phases.update(obs, policy, est, verbose)
            runtime = time.perf_counter() - tick - acquisition[-1]
            plan_ms = 1e3 * sum(policy.plan.elapsed[n:])
            judge.sample(world, obs, policy, est, runtime, plan_ms, cfg.sample_s)
            if policy.stage in ("DONE", "ABORT") or i == limit:
                break
            before = time.perf_counter()
            world.advance(arm, hand, policy.pulse)
            judge.steps[-1] += time.perf_counter() - before
            if cfg.detail:
                judge.rows[-1][11] = judge.steps[-1] * 1e3
            ticks.append(time.perf_counter() - tick)
            if cfg.realtime:
                remaining = start + (i + 1) * cfg.sample_s - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                else:
                    lateness.append(-remaining)
        wall = time.perf_counter() - start
        if phases.writer:
            phases.writer.writerows(phases.rows)
        extra = stream.summary()
        extra.update(
            visual_phases=phases.events,
            total_tick_ms=distribution(ticks),
            paced_ticks=len(ticks) if cfg.realtime else 0,
            late_by_ms=distribution(lateness),
            acquisition_ms=distribution(acquisition),
            pause_ticks=policy.approach.pauses,
            tactile_updates=policy.contact_update.count,
            max_approach_radial_mm=round(policy.max_radial * 1000, 4),
        )
        result = judge.finish(policy, stream.receiver, wall, len(lateness), extra)
        close = next((e["t"] for e in policy.events if e["stage"] == "CLOSE"), None)
        result["early_contact"] = judge.first is not None and (
            close is None or judge.first <= close + 1e-9
        )
        if result["early_contact"]:
            result["success"] = False
            result["failure"].append("premature contact before commanded closure")
        if cfg.detail:
            (directory / "summary.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        return result
