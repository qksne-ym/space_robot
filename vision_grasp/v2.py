"""V2 entry point. Reuse the V1 plant, protocol, CLI units and independent scoring."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
from contextlib import ExitStack
import time
import json
from pathlib import Path
import numpy as np
from vision_grasp.config.settings import Config
from vision_grasp.main import parse
from vision_grasp.task.grasp_v2 import GuidedGrasp
from vision_grasp.estimation.adaptive_filter import AdaptiveFilter


VARIANTS = ('full','guard','timing','multi_seed','redundancy','no_mpc')
from vision_grasp.sim.world import World,open_bridge
from vision_grasp.perception.pipeline import Stream
from vision_grasp.planning.collision import CollisionGuard
from vision_grasp.evaluation.metrics import Score,distribution


def run(cfg, variant='full', verbose=False):
    if variant not in VARIANTS:
        raise ValueError('Unknown V2 variant')
    cfg.verify()
    m = None
    if cfg.publish or cfg.mode=='image':
        from vision_grasp.sim.camera import load_model
        m = load_model()
    if cfg.extended:
        from vision_grasp.sim.extended import enable_extended
        m = enable_extended(m)
    w = World(cfg,m)
    judge = Score(w)
    with ExitStack() as stack:
        bridge = stack.enter_context(open_bridge(w.m))
        policy = GuidedGrasp(cfg,w.m,bridge,CollisionGuard(w.m),variant)
        stack.callback(policy.close)
        diagnostics = []
        early = False
        stream = Stream(cfg,w.m)
        stack.callback(stream.close)
        if policy.full:
            stream.receiver.filter = AdaptiveFilter()
        viewer = None
        if cfg.viewer:
            import mujoco.viewer
            viewer = stack.enter_context(mujoco.viewer.launch_passive(w.m,w.d))
            with viewer.lock():
                viewer.cam.lookat[:] = (1.35,0,0)
                viewer.cam.distance,viewer.cam.azimuth,viewer.cam.elevation = 5.,145.,-28.
        realtime = cfg.realtime or cfg.viewer
        misses = 0
        start = time.perf_counter()
        last = ''
        full,acquisition,command_age = [],[],[]
        for i in range(round(cfg.timeout/cfg.sample_s)+1):
            tic = time.perf_counter()
            obs = w.sense()
            a0 = time.perf_counter()
            stream.capture(w,obs)
            a1 = time.perf_counter()
            acquisition.append(a1-a0)
            est = stream.update(obs)
            n = len(policy.plan.elapsed)
            if policy.stage in ('SEARCH','PLAN','TURN','MATCH','SYNC','APPROACH','LOST') and obs.touch.load.max()>.1:
                early = True
            arm,hand = policy.tick(obs,est)
            end = time.perf_counter()
            compute = end-a1+a0-tic
            if est is not None:
                command_age.append(est.age+compute)
            plan_ms = 1e3*sum(policy.plan.elapsed[n:])
            judge.sample(w,obs,policy,est,compute,plan_ms,cfg.sample_s)
            if cfg.detail:
                app = policy.approach
                diagnostics.append([round(obs.time,6),policy.stage,policy.arms.sigma,policy.depth*1000,
                    app.alpha,app.speed*1000,app.radial*1000,app.axis_error*1000,app.relative*1000,
                    np.rad2deg(app.tilt),1000*policy.width[0],1000*policy.width[1],
                    app.mpc.predicted_mm,int(app.monitor.clear),1000*policy.forecast_error,
                    *getattr(est,'r_scale',(1.,1.)),*getattr(est,'q_scale',(1.,1.))])
            if verbose and policy.stage!=last:
                print(f'{obs.time:7.3f} {policy.stage:10s} {policy.message}',flush=True)
            last = policy.stage
            if last in ('DONE','ABORT') or i==round(cfg.timeout/cfg.sample_s):
                break
            before = time.perf_counter()
            w.advance(arm,hand,policy.pulse)
            compute += time.perf_counter()-before
            judge.steps[-1] = compute
            if cfg.detail:
                judge.rows[-1][11] = compute*1e3
            if viewer and i%4==0:
                if not viewer.is_running():
                    break
                viewer.sync()
            full.append(time.perf_counter()-tic)
            if realtime:
                remaining = start + (i+1)*cfg.sample_s - time.perf_counter()
                if remaining>0:
                    time.sleep(remaining)
                else:
                    misses += 1
        wall = time.perf_counter()-start
        extra = stream.summary()
        extra.update(total_tick_ms=distribution(full),acquisition_ms=distribution(acquisition),
                     exposure_to_command_ms=distribution(command_age))
        app = policy.approach
        extra.update(tactile_updates=policy.contact_update.count,
                     max_tactile_update_mm=1000*policy.contact_update.peak,
                     variant=variant, planning_jobs=getattr(policy.plan,'history',[]),
                     async_planning=bool(policy.full and realtime),
                     min_approach_sigma=round(float(policy.min_sigma),6) if policy.min_sigma<1. else None,
                     gradient_updates=policy.arms.gradient_updates, forecast_checks=app.monitor.calls,
                     pause_ticks=app.pauses, realign_ticks=app.realignments, mpc_updates=app.mpc.calls,
                     max_approach_radial_mm=round(1e3*policy.max_radial,4),early_contact=bool(early))
        result = judge.finish(policy,stream.receiver,wall,misses,extra)
        close = next((e['t'] for e in policy.events if e['stage']=='CLOSE'),None)
        if judge.first is not None and (close is None or judge.first<=close+1e-9):
            result['early_contact'] = True
        if result['early_contact']:
            result['success'] = False
            result['failure'].append('premature contact before commanded closure')
        if cfg.detail:
            import csv
            directory = Path(cfg.out)
            with (directory/'guidance.csv').open('w',newline='') as f:
                writer = csv.writer(f)
                writer.writerow('time_s stage sigma10 depth_mm feed_fraction feed_mm_s radial_mm axial_mm relative_mm_s tilt_deg radial_3sigma_mm axial_3sigma_mm predicted_mm clear forecast_change_mm R_pos R_rot Q_pos Q_rot'.split())
                writer.writerows(diagnostics)
            (directory/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        return result



def main():
    cli = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    cli.add_argument('--variant',choices=VARIANTS,default='full')
    args,rest = cli.parse_known_args()
    if '--help' in rest:
        print('V2 --variant {'+', '.join(VARIANTS)+'} (default full)')
    cfg = parse(rest)
    if cfg.out==Config.out:
        cfg.out = 'vision_grasp/results/latest_v2'
    result = run(cfg,args.variant,True)
    keys = ('success','failure','variant','sim_s','wall_s','six_pad_s','max_slip_mm',
            'max_rotation_drift_deg','peak_normal_N','early_contact','min_approach_sigma',
            'pause_ticks','mpc_updates','control_physics_ms','receiver')
    print(json.dumps({k:result[k] for k in keys},indent=2))
    print(Path(cfg.out).resolve()/'summary.json')
    return 0 if result['success'] else 2


if __name__=='__main__':
    raise SystemExit(main())
