"""Reproduce chapter 11 with synthetic poses only. No robot or GUI required."""
import argparse
import csv
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from vision_grasp.estimation.adaptive_filter import AdaptiveFilter
from vision_grasp.estimation.predictor import exp, log
from vision_grasp.estimation.target_filter import Observation, TargetFilter
from vision_grasp.estimation.uncertainty import budget, ready
from vision_grasp.perception.mock_vision import MockVision
from vision_grasp.perception.vision_receiver import OFFSETS, VisionReceiver

V = np.array([0., .005, .001])
W = np.array([.003, .001, .006])
P0 = np.array([2.65, 0., 0.])
POS, ROT = .0003, np.deg2rad(.03)
COV = np.diag([POS**2]*3 + [ROT**2]*3)


def startup_trial(seed, pos_mm, rot_deg):
    """Nominal 20 Hz/50 ms camera. Same packets for a V1 and V2 first plan.

    Return one row per version. Columns are startup (s), true current position
    (mm) and angle (deg) errors, 5.4 s worst TCP-center forecast error (mm),
    forecast lateral and axial directional widths (mm). No robot feedback.
    """
    kwargs = dict(pos_std=pos_mm/1000, rot_std=np.deg2rad(rot_deg))
    source = MockVision(**kwargs, seed=seed)
    receivers = [VisionReceiver(**kwargs), VisionReceiver(**kwargs)]
    receivers[1].filter = AdaptiveFilter()
    rows = np.full((2, 6), np.nan)
    depth, ahead = .15, 5.4
    arms = OFFSETS - np.array([depth, 0., 0.])
    for k in range(240):
        t, now = k/20., (k+1)/20.
        source.capture(t, P0 + V*t, exp(W*t))
        packets = source.poll(now)
        for i, receiver in enumerate(receivers):
            if np.isfinite(rows[i, 0]):
                continue
            for packet in packets:
                receiver.ingest(packet, now)
            e = receiver.predict(now)
            if not (e is not None and e.count >= 8 and e.streak >= 5):
                continue
            if i and not ready(e):
                continue
            p, R = e.ahead(ahead)
            target = P0 + V*(now+ahead) + arms @ exp(W*(now+ahead)).T
            point_error = np.linalg.norm(p + arms @ R.T - target, axis=1).max()
            rows[i] = [now, 1000*np.linalg.norm(e.p - P0 - V*now),
                       np.rad2deg(np.linalg.norm(log(e.R @ exp(-W*now)))),
                       point_error*1000, *(1000*np.array(budget(e, depth, ahead)))]
        if np.isfinite(rows[:, 0]).all():
            break
    return rows


def disturbance_trial(seed, case):
    """Compare V1, V2 quiet-flight Q only, and full V2 on identical frames.

    Columns are position error (mm), speed-vector error (mm/s), frame rejection
    indicator, R multipliers (p,theta), Q multipliers (v,omega), and spin error
    (deg/s). Return one row per 50 ms for each filter.
    """
    if case not in ('quiet', 'jitter', 'acceleration', 'spin'):
        raise ValueError(case)
    filters = [TargetFilter(), TargetFilter(accel_noise=.00015, angular_noise=.00035),
               AdaptiveFilter()]
    rng = np.random.default_rng(seed)
    rows = np.empty((3, 160, 8))
    accel = np.array([.6, -.8, 0.]) * (.012 if case == 'acceleration' else 0.)
    alpha = .022 if case == 'spin' else 0.
    axis = W / np.linalg.norm(W)
    for i in range(160):
        t = i*.05
        tau = np.clip(t-3., 0., 2.)
        ramp = .5*tau**2 + 2.*max(t-5., 0.)
        v, omega = V + accel*tau, W + axis*alpha*tau
        p = P0 + V*t + accel*ramp
        R = exp(W*t + axis*alpha*ramp)
        sigma = POS * (3 if case == 'jitter' and 3 <= t < 7 else 1)
        z = Observation(t, p + sigma*rng.normal(size=3),
                        exp(ROT*rng.normal(size=3)) @ R, COV)
        # Score at the actual delivery time, including the acceleration in
        # the 50 ms between exposure and delivery.
        active = float(3 <= t < 5)
        true_p = p + .05*v + .5*active*accel*.05**2
        true_v = v + active*accel*.05
        true_w = omega + active*axis*alpha*.05
        for j, f in enumerate(filters):
            rejected = f.observe(z) != 'accepted'
            e = f.predict(t+.05)
            rows[j, i] = [np.linalg.norm(e.p - true_p)*1e3,
                          np.linalg.norm(e.v - true_v)*1e3, rejected,
                          *getattr(e, 'r_scale', (1., 1.)),
                          *getattr(e, 'q_scale', (1., 1.)),
                          np.rad2deg(np.linalg.norm(e.omega - true_w))]
    return rows


STARTUP = ('ready_s', 'body_mm', 'body_deg', 'worst_tcp_mm', 'lateral_3sigma_mm', 'axial_3sigma_mm')
MOTION = ('position_mm', 'velocity_mm_s', 'rejected_fraction', 'rotation_rate_deg_s')
VERSIONS = ('v1', 'fixed_quiet', 'adaptive')


def _values(names, row):
    return {name: float(v) if np.isfinite(v) else None for name, v in zip(names, row)}


def experiment(seeds=100, out=Path('logs/v2_estimation')):
    """Write one row per case, seed and method. Seed numbers start at zero."""
    if seeds <= 0:
        raise ValueError('seeds must be positive')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = {'n_seeds': seeds, 'first_seed': 0, 'startup': {}, 'disturbance': {}}
    with (out/'startup.csv').open('w', newline='', encoding='utf8') as file:
        writer = csv.writer(file)
        writer.writerow(('pos_mm', 'rot_deg', 'seed', 'version', *STARTUP))
        for mm, deg in [(.3, .03), (1., .1), (5., 2.)]:
            label = f'{mm:g}mm_{deg:g}deg'
            results = report['startup'][label] = {}
            a = np.asarray([startup_trial(k, mm, deg) for k in range(seeds)])
            for j, name in enumerate(('v1', 'adaptive')):
                for k, pair in enumerate(a):
                    writer.writerow((mm, deg, k, name, *_values(STARTUP, pair[j]).values()))
                valid = a[np.isfinite(a[:, j, 0]), j]
                stats = results[name] = {'ready_by_12s': len(valid)}
                if len(valid):
                    for q in (50, 95):
                        stats[f'p{q}'] = _values(STARTUP, np.percentile(valid, q, axis=0))
                print(label, name, 'ready', len(valid), 'p50', stats.get('p50'), flush=True)
    with (out/'disturbance.csv').open('w', newline='', encoding='utf8') as file:
        writer = csv.writer(file)
        writer.writerow(('case', 'seed', 'version', *MOTION, 'R_pos_median', 'R_rot_median',
                         'Q_pos_raised', 'Q_rot_raised'))
        for label in ('quiet', 'jitter', 'acceleration', 'spin'):
            results = report['disturbance'][label] = {}
            a = np.asarray([disturbance_trial(k, label)[:, 60:140] for k in range(seeds)])
            for j, name in enumerate(VERSIONS):
                window = a[:, j]
                means = window.mean(axis=1)[:, [0, 1, 2, 7]]
                boosts = np.any(window[:, :, 5:7] > 1., axis=1)
                medians = np.median(window[:, :, 3:5], axis=1)
                for k in range(seeds):
                    writer.writerow((label, k, name, *means[k], *medians[k], *boosts[k].astype(int)))
                stats = results[name] = _values(MOTION, means.mean(axis=0))
                stats['R_median'] = np.median(window[:, :, 3:5], axis=(0, 1)).tolist()
                stats['Q_changed_seeds'] = boosts.sum(axis=0).tolist()
                print(label, name, stats, flush=True)
    path = out/'summary.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(path)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=100)
    parser.add_argument('--out', type=Path, default=Path('logs/v2_estimation'))
    args = parser.parse_args()
    experiment(args.seeds, args.out)
