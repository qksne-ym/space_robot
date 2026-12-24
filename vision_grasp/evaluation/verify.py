"""Cross-check the published experiment artifacts on disk, without running control."""
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
import csv
import json

import cv2
import mujoco as mj
import numpy as np

from vision_grasp.config.settings import SCENE, SITES
from vision_grasp.evaluation.campaign import aggregate, cases, digest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results'


def require(condition, error):
    if not condition:
        raise ValueError(error)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def check_trials(name, stress, expected):
    folder = BASE / name
    meta = read(folder/'manifest.json')
    require(meta == dict(source_sha256=digest(), stress=stress, first=0,
                         seeds_per_case=expected), 'code or manifest differs: '+name)
    raw = [json.loads(line) for line in (folder/'trials.jsonl').read_text().splitlines()]
    configurations = cases(stress)
    keys = {(label, seed) for label in configurations for seed in range(expected)}
    actual = {(r['case'], r['seed']) for r in raw}
    require(keys==actual and len(raw)==len(keys), 'missing or duplicate trial')
    for r in raw:
        c = replace(configurations[r['case']], seed=r['seed'])
        require(r['config']==json.loads(json.dumps(asdict(c))), 'config differs from trial')
        if r['success']:
            require(not r['failure'] and not r['unexpected_contacts'] and
                    r['hold_s']>=c.hold and r['six_pad_s']>=.99*c.hold and
                    r['longest_dropout_s']<=.05 and r['min_joint_margin_rad']>=0 and
                    r['max_slip_mm']<3 and r['max_rotation_drift_deg']<2 and
                    r['peak_normal_N']<=c.max_force and r['test_impulse_Ns']>=.28 and
                    r['events'][-1]['stage']=='DONE', 'invalid success')
    require(aggregate(raw)==read(folder/'summary.json'), 'summary differs from raw events')
    return dict(total=len(raw), passed=sum(r['success'] for r in raw),
                found_intercept=sum(bool(r['intercepts']) for r in raw),
                entered_close=sum(r['attempts']>0 for r in raw),
                unexpected_contacts=sum(bool(r['unexpected_contacts']) for r in raw),
                early_pad_touch=sum(r['attempts']==0 and r['first_contact_s'] is not None for r in raw),
                unsuccessful=Counter(r['failure'][0] for r in raw if not r['success']),
                success_by_case={k:[v['passed'],v['n']] for k,v in aggregate(raw).items()})


def check_live():
    live = BASE/'live'
    s = read(live/'summary.json')
    replay = read(BASE/'replay/summary.json')
    require(s['success'] and replay['success'] and s['events']==replay['events'], 'replay failed')
    with np.load(live/'trajectory.npz') as a, np.load(BASE/'replay/trajectory.npz') as b:
        for k in ('t','qpos','load','stage'):
            np.testing.assert_array_equal(a[k],b[k])
        t, states, load, stage = (a[k] for k in ('t','qpos','load','stage'))
    with (live/'metrics.csv').open() as f:
        rows = list(csv.DictReader(f))
    require(len(t)==len(rows), 'data length')
    np.testing.assert_allclose(np.diff(t),.005,atol=1e-9)
    np.testing.assert_array_equal(t,[float(r['time_s']) for r in rows])
    np.testing.assert_array_equal(stage,[r['stage'] for r in rows])
    np.testing.assert_allclose(load,[[float(r[k]) for k in list(rows[0])[-6:]] for r in rows])
    # Reconstruct both hand poses directly from the original kinematic model.
    # No recorded slip, target velocities or controller transformations are used.
    m = mj.MjModel.from_xml_path(str(SCENE))
    d = mj.MjData(m)
    sites = [m.site(x).id for x in SITES]
    target = m.body('target_satellite').id
    positions, orientations = [], []
    mask = np.isin(stage,['HOLD','DONE'])
    for q in states[mask]:
        d.qpos[:] = q
        mj.mj_fwdKinematics(m,d)
        R = d.xmat[target].reshape(3,3)
        positions.append((d.site_xpos[sites]-d.xpos[target]) @ R)
        orientations.append(R.T @ d.site_xmat[sites].reshape(2,3,3))
    P,Q = np.array(positions),np.array(orientations)
    slips = 1000*np.linalg.norm(P-P[0],axis=-1).max(axis=1)
    trace = np.einsum('thij,hij->th', Q,Q[0])
    angles = np.rad2deg(np.arccos(np.clip((trace-1)*.5,-1,1))).max(axis=1)
    np.testing.assert_allclose(np.maximum.accumulate(slips),np.array([float(r['slip_mm']) for r in rows])[mask],atol=1e-8)
    np.testing.assert_allclose(np.maximum.accumulate(angles),np.array([float(r['drift_deg']) for r in rows])[mask],atol=3e-6)
    np.testing.assert_allclose([slips.max(),angles.max(),load[mask].min(),load.max()],
                   [s['max_slip_mm'],s['max_rotation_drift_deg'],s['min_hold_N'],s['peak_normal_N']],atol=6e-6)
    require(not s['unexpected_contacts'] and s['six_pad_s']==5.0 and load[mask].min()>.45,'incomplete hold')
    sent = [json.loads(l) for l in (live/'sent.jsonl').read_text().splitlines()]
    observed = [json.loads(l) for l in (live/'observations.jsonl').read_text().splitlines()]
    by_seq = {msg['seq']:msg for msg in sent}
    require(len(observed)==s['receiver']['accepted']==s['receiver']['received'], 'message count')
    for msg in observed:
        arrival = msg.pop('arrival_ns')
        require(arrival>=msg['capture_ns'] and by_seq[msg['seq']]==msg,'received payload mismatch')
    video = cv2.VideoCapture(str(live/'capture.mp4'))
    frames = 0
    fps = video.get(cv2.CAP_PROP_FPS)
    while True:
        ok, frame = video.read()
        if not ok:
            break
        require(frame.shape==(900,1600,3) and frame[::16,::16].std()>5., 'empty or wrong-sized frame')
        frames += 1
    video.release()
    require(fps==24 and frames==591,'video is incomplete')
    return dict(replay_identical=True,samples=len(t),video_frames=frames,poses_sent=len(sent),
                poses_used=len(observed),slip_mm=round(float(slips.max()),5),
                rotation_deg=round(float(angles.max()),5),min_pad_N=round(float(load[mask].min()),5),
                over_5ms=sum(float(r['control_physics_ms'])>5 for r in rows))


def main():
    result = dict(controller_sha256=digest(),campaign=check_trials('campaign',False,100),
                  stress=check_trials('stress',True,2),live=check_live())
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    main()
