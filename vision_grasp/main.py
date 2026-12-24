"""Run the complete two-arm capture loop from the project root."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
from contextlib import ExitStack
import time
import json
from pathlib import Path
import numpy as np
from vision_grasp.config.settings import Config
from vision_grasp.task.grasp_fsm import Grasp
from vision_grasp.sim.world import World,open_bridge
from vision_grasp.perception.pipeline import Stream
from vision_grasp.planning.collision import CollisionGuard
from vision_grasp.evaluation.metrics import Score,distribution


def run(cfg, verbose=False):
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
        policy = Grasp(cfg,w.m,bridge,CollisionGuard(w.m))
        stream = Stream(cfg,w.m)
        stack.callback(stream.close)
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
            arm,hand = policy.tick(obs,est)
            end = time.perf_counter()
            compute = end-a1+a0-tic
            if est is not None:
                command_age.append(est.age+compute)
            plan_ms = 1e3*sum(policy.plan.elapsed[n:])
            judge.sample(w,obs,policy,est,compute,plan_ms,cfg.sample_s)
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
        return judge.finish(policy,stream.receiver,wall,misses,extra)


def parse(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['mock','zmq','image','replay'],default='mock')
    p.add_argument('--task',choices=['grasp','track'],default='grasp')
    p.add_argument('--episode',default='sim01')
    p.add_argument('--static',action='store_true')
    p.add_argument('--velocity',type=float,nargs=3,metavar=('X','Y','Z'),help='initial velocity, mm/s')
    p.add_argument('--omega',type=float,nargs=3,metavar=('X','Y','Z'),help='initial angular velocity, deg/s')
    p.add_argument('--offset',type=float,nargs=3,default=[0,0,0],help='initial offset, mm')
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--hz',type=float,default=20.)
    p.add_argument('--delay-ms',type=float,default=50.)
    p.add_argument('--jitter-ms',type=float,default=0.)
    p.add_argument('--noise-mm',type=float,default=.3)
    p.add_argument('--noise-deg',type=float,default=.03)
    p.add_argument('--drop',type=float,default=0.)
    p.add_argument('--occlude',action='append',type=float,nargs=2,default=[],metavar=('FROM','TO'))
    p.add_argument('--kind',choices=['body','disk','tcp'],default='body')
    p.add_argument('--frame',choices=['base','world','camera_optical'],default='base')
    p.add_argument('--out',default=Config.out)
    p.add_argument('--replay',default='')
    p.add_argument('--endpoint',default=Config.endpoint)
    p.add_argument('--publish',default='',help='RGB-D PUB endpoint')
    p.add_argument('--calibration',default='',help='JSON with p_BC_m and R_BC')
    p.add_argument('--timeout',type=float,default=42.)
    p.add_argument('--hold',type=float,default=5.)
    p.add_argument('--push',type=float,default=2.,help='Y disturbance force in N, 150 ms')
    p.add_argument('--viewer',action='store_true')
    p.add_argument('--realtime',action='store_true')
    p.add_argument('--extended',action='store_true')
    p.add_argument('--substeps',type=int,choices=(1,2,5),default=1)
    a = p.parse_args(args)
    cfg = Config(**{k:v for k,v in vars(a).items() if k in Config.__dataclass_fields__ and v is not None})
    if a.static:
        cfg.velocity = cfg.rotation = (0.,)*3
    if a.velocity:
        cfg.velocity = tuple(np.array(a.velocity)*.001)
    if a.omega:
        cfg.rotation = tuple(np.deg2rad(a.omega))
    cfg.offset = tuple(np.array(a.offset)*.001)
    cfg.pos_std,cfg.rot_std = a.noise_mm*.001,float(np.deg2rad(a.noise_deg))
    cfg.delay,cfg.jitter = a.delay_ms*.001,a.jitter_ms*.001
    cfg.occlusions = tuple(map(tuple,a.occlude))
    if cfg.mode=='zmq':
        cfg.realtime = True
    if cfg.mode=='replay' and not cfg.replay:
        p.error('specify --replay observations.jsonl')
    return cfg


def main():
    cfg = parse()
    result = run(cfg,True)
    keys = ('success','failure','sim_s','wall_s','six_pad_s','max_slip_mm',
            'max_rotation_drift_deg','peak_normal_N','control_physics_ms','receiver')
    print(json.dumps({k:result[k] for k in keys},indent=2))
    print(Path(cfg.out).resolve()/'summary.json')
    return 0 if result['success'] else 2


if __name__=='__main__':
    raise SystemExit(main())
