"""Evaluate pixel-only estimates in synthetic scenes. Truth is confined to this scorer."""
import argparse
import csv
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np
from check.model import ARMS, SITES, home
from vision_grasp.perception.image_pose import estimate_pose
from vision_grasp.sim.camera import load_model, RGBDCamera, P_BC, R_BC


def _skew(z):
    a, b, c = z
    return np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])


def stage_occlusion(m, d):
    """Arrange BOTH hands around the disks for a static line-of-sight stress test.

    This constructs a test image via direct kinematics. It is deliberately
    outside the detector, and has no role in planning, control or grasp scoring.
    """
    arm_joints = [m.joint(a).id for a in ARMS]
    iq, iv = m.jnt_qposadr[arm_joints], m.jnt_dofadr[arm_joints]
    for s in ('left', 'right'):
        d.joint(s+'_joint6').qpos[0] = 3.2
        for i in (1,2,3):
            d.joint(f'{s}_finger{i}_bend').qpos[0] = .257
    target_axis = d.body('target_satellite').xmat.reshape(3,3)[:,0]
    goals = [d.geom(f'target_{s}_capture_disk').xpos-.0275534*target_axis
             for s in ('left','right')]
    J = np.empty((6,m.nv))
    for _ in range(60):
        mj.mj_forward(m, d)
        A, e = [], []
        for s, goal in zip(SITES,goals):
            z = d.site(s).xmat.reshape(3,3)[:,2]
            mj.mj_jacSite(m, d, J[:3], J[3:], m.site(s).id)
            A.extend([J[:3,iv], -.25*_skew(z)@J[3:,iv]])
            e.extend([goal-d.site(s).xpos,.25*(target_axis-z)])
        A, e = np.vstack(A), np.concatenate(e)
        if np.linalg.norm(e)<1e-6:
            return
        dq = np.linalg.solve(A.T@A+.0001*np.eye(14), A.T@e)
        d.qpos[iq] += dq/max(1.,np.max(np.abs(dq))/.25)
    raise RuntimeError('Could not stage the desired camera test')


def error(m, d, packet):
    measured = packet['poses'][0]
    p = P_BC + R_BC@measured['p_m']
    R = np.empty(9)
    mj.mju_quat2Mat(R, np.roll(measured['q_xyzw'], 1))
    R = R_BC@R.reshape(3,3)
    gt = d.body('target_satellite')
    gt_R = gt.xmat.reshape(3,3)
    rot = np.arccos(np.clip((np.trace(R@gt_R.T)-1)/2, -1., 1.))
    disk_err = []
    for side in ('left', 'right'):
        key = f'target_{side}_capture_disk'
        disk_err.append(np.linalg.norm(p+R@m.geom(key).pos-d.geom(key).xpos))
    return dict(body_mm=1000*np.linalg.norm(p-gt.xpos), angle_deg=np.rad2deg(rot),
                disk_mm=1000*max(disk_err))


def evaluate(n=100, seed=389, out=None):
    """A fresh sample of n front views and n close-up views. No control loop."""
    rng = np.random.default_rng(seed)
    m = load_model()
    if out:
        out = Path(out)
        out.mkdir(parents=True,exist_ok=True)
    rows, summary = [], {}
    with RGBDCamera(m) as cam:
        cam.capture(home(m), 0)  # warm up the GL context
        for case, bound, angle in [('home',.08,.17), ('occluded',.025,.08)]:
            block = []
            for i in range(n):
                d = home(m)
                if i:
                    q = d.joint('target_free').qpos
                    q[:3] += rng.uniform(-bound, bound, 3)
                    mj.mju_quatIntegrate(q[3:],rng.uniform(-angle,angle,3),1.)
                    mj.mj_forward(m,d)
                if case == 'occluded':
                    stage_occlusion(m,d)
                start = time.perf_counter()
                frame = cam.capture(d,i)
                mid = time.perf_counter()
                msg = estimate_pose(frame)
                end = time.perf_counter()
                row = dict(case=case, i=i, valid=msg['valid'], reason=msg.get('reason',''),
                           capture_ms=(mid-start)*1000, infer_ms=(end-mid)*1000)
                if msg['valid']:
                    row.update(error(m,d,msg))
                block.append(row)
                if i == 0 and out:
                    np.savez_compressed(out/(case+'.npz'), meta=json.dumps(frame.meta),
                                        rgb=frame.rgb, depth=frame.depth)
            rows.extend(block)
            valid = [r for r in block if r['valid']]
            summary[case] = dict(count=n, valid=len(valid), seed=seed)
            for key in ('body_mm', 'angle_deg', 'disk_mm', 'capture_ms', 'infer_ms'):
                samples = [r[key] for r in block if key in r]
                if samples:
                    summary[case][key] = dict(zip(('p50','p95','max'),np.percentile(samples,[50,95,100])))
    if out:
        with (out/'frames.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=['case','i','valid','reason','capture_ms',
                                                 'infer_ms','body_mm','angle_deg','disk_mm'])
            writer.writeheader()
            writer.writerows(rows)
        (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--n',type=int,default=100)
    cli.add_argument('--seed',type=int,default=389)
    cli.add_argument('--out',default='vision_grasp/results/camera')
    print(json.dumps(evaluate(**vars(cli.parse_args())),indent=2))
