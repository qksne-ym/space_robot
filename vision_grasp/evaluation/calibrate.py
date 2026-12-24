"""Static fixture *initialization* from a saved pre-grasp. Both bases remain free."""
import argparse
import csv
import numpy as np
from pathlib import Path
import mujoco as mj
from vision_grasp.sim.world import World, open_bridge
from vision_grasp.sim.extended import enable_extended
from vision_grasp.control.gripper_controller import Hands
from vision_grasp.config.settings import Config, DEPTH
from check.model import ARMS


def probe(reference, active, depth, eccentricity, desired=4., steps=500):
    cfg = Config(nominal_force=desired,velocity=(0.,0.,0.),rotation=(0.,0.,0.))
    w = World(cfg,enable_extended())
    with np.load(reference) as a:
        q0 = a['qpos'][np.where(a['stage']=='CLOSE')[0][0]]
    d,m = w.d,w.m
    d.qpos[:] = q0
    d.qvel[:] = 0.
    d.joint('target_free').qpos[:2] += (depth-DEPTH,eccentricity)
    q = d.qpos[m.jnt_qposadr[[m.joint(n).id for n in ARMS]]].copy()
    origins = d.joint('target_free').qpos[:3].copy()
    fingers = Hands(cfg)
    mask = np.arange(6)<active
    data = []
    impact = None
    for k in range(steps):
        o = w.sense()
        cmd = fingers.update(o.touch,True,mask)
        if impact is None and o.touch.load.max()>.1:
            impact = o.time
        if o.touch.bumper:
            break
        data.append(o.touch.load)
        w.advance(q,cmd)
    drift = np.linalg.norm(d.joint('target_free').qpos[:3]-origins)
    samples = np.asarray(data)
    return dict(fingers=active,depth_mm=round(depth*1000,4),ecc_mm=1000*eccentricity,
                goal_N=desired,first_s=round(impact,4) if impact is not None else None,
                peak_N=round(float(samples.max(initial=0)),5),
                min_mean_last_0p5s_N=round(float(samples[-100:,:active].mean(axis=0).min()),4) if len(samples)>=100 else 0.,
                loaded_fraction=float((samples[-100:,:active].min(axis=1)>.45).mean()) if len(samples)>=100 else 0.,
                drift_mm=round(1000*float(drift),4),bumper=bool(o.touch.bumper))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trajectory',default='vision_grasp/results/static/trajectory.npz')
    p.add_argument('--out',default='vision_grasp/results/calibration.csv')
    args = p.parse_args()
    rows = [probe(args.trajectory,n,DEPTH,0.) for n in (1,3)]
    rows += [probe(args.trajectory,6,x,y) for x in (.019,.024,DEPTH,.031,.036,.041) for y in (0.,.003)]
    rows += [probe(args.trajectory,6,DEPTH,0.,desired) for desired in (2.,6.)]
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    with open(args.out,'w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(Path(args.out).read_text())


if __name__=='__main__':
    main()
