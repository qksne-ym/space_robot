"""Finite, no-contact two-arm approach test for space-robot. No grasp."""
import argparse
import csv
from contextlib import nullcontext
import time

import mujoco as mj
import numpy as np

from model import ARMS, Bridge, PATH, ROOT, SIDES, SITES, home

SWING, APPROACH, SETTLE = 8., 4., 3.
STANDOFF = .10  # distances in this demo refer to disk centers


def quintic(t, T):
    u = np.clip(t/T, 0., 1.)
    return (u**3*(10-15*u+6*u*u), 30*(u*(1-u))**2/T, 60*u*(1-u)*(1-2*u)/T**2)


def axes(d):
    return np.array([d.site(s).xmat.reshape(3, 3)[:, 2] for s in SITES])


def disks(d):
    pos = np.array([d.geom('target_'+s+'_capture_disk').xpos for s in SIDES])
    normal = np.array([d.geom('target_'+s+'_capture_disk').xmat.reshape(3, 3)[:, 2]
                       for s in SIDES])
    return pos, normal


def solve_task(J, z, dp, dz, damping):
    # Control 3D position and approach axis per gripper, leaving roll free.
    A, b = [], []
    for i, (a, b0, c) in enumerate(z):
        skew = np.array([[0., -c, b0], [c, 0., -a], [-b0, a, 0.]])
        A.extend([J[6*i:6*i+3], -.25*skew @ J[6*i+3:6*i+6]])
        b.extend([dp[i], .25*dz[i]])
    A = np.vstack(A)
    return np.linalg.solve(A.T @ A + damping**2*np.eye(14), A.T @ np.concatenate(b))


def endpoint(m, bridge, qi, limits, distance):
    # Nominal endpoint for the first phase only. The base remains free in mj_step.
    scratch = home(m)
    pos, normal = disks(scratch)
    goal = pos - distance*normal
    # Seed both wrists facing forward instead of back toward the servicer.
    for s, angle in zip(SIDES, (2.98, 3.32)):
        scratch.joint(s+'_joint6').qpos[0] = angle
    for _ in range(60):
        mj.mj_forward(m, scratch)
        x, J, _, _ = bridge.compute(scratch)
        z = axes(scratch)
        if np.linalg.norm(goal-x) + np.linalg.norm(normal-z) < 1e-6:
            return scratch.qpos[qi].copy()
        change = solve_task(J[:, bridge.arm_cols], z, goal-x, normal-z, .01)
        step = change/max(1., np.max(np.abs(change))/.18)
        scratch.qpos[qi] = np.clip(scratch.qpos[qi]+step, limits[:, 0]+.06, limits[:, 1]-.06)
    raise RuntimeError('Nominal inverse kinematics did not converge')


def first_contact(m, d):
    for g0, g1 in d.contact.geom:
        print(f'Contact at {d.time:.3f} s between',
              m.geom(g0).name or m.body(m.geom_bodyid[g0]).name, 'and',
              m.geom(g1).name or m.body(m.geom_bodyid[g1]).name)


def simulate(m, d, bridge, viewer, direct):
    dt = m.opt.timestep
    ids = np.array([m.joint(n).id for n in ARMS])
    qi, vi = m.jnt_qposadr[ids], m.jnt_dofadr[ids]
    ai = np.array([m.actuator(n).id for n in ARMS])
    if not np.array_equal(m.actuator_trnid[ai, 0], ids):
        raise ValueError('Unexpected arm transmissions')
    limits = m.jnt_range[ids]
    low, high = m.actuator_ctrlrange[ai].T
    kp, kv = m.actuator_gainprm[ai, 0], -m.actuator_biasprm[ai, 2]
    # The rest of the servicer hinges are fingers. Their position targets stay at 0.
    cols = bridge.arm_cols - 6
    q_start = d.qpos[qi].copy()
    distance = STANDOFF if direct else .18
    q_end = endpoint(m, bridge, qi, limits, distance)
    t_end = SWING if direct else SWING + APPROACH + SETTLE
    count = round(t_end/dt)
    turn_end = round(SWING/dt)
    peak_torque = peak_speed = peak_angle = 0.
    margin = np.inf
    peak_error = np.zeros(2)
    stem = 'direct' if direct else 'approach'
    print(f'{stem}: nominal turn endpoint {distance:.2f} m before each disk center')
    start = time.monotonic()
    with (ROOT / f'logs/{stem}.csv').open('w', newline='') as log:
        out = csv.writer(log)
        out.writerow(['time_s', 'left_error_m', 'right_error_m', 'left_axis_deg', 'right_axis_deg',
                      'base_angle_deg', 'contacts'] + [f'{s}_{a}_m' for s in SIDES for a in 'xyz']
                     + [f'{name}_rad' for name in ARMS])
        for k in range(count+1):
            # Recompute the pose at q(t), as mj_step has advanced qpos.
            mj.mj_forward(m, d)
            if d.ncon:
                first_contact(m, d)
                if direct:
                    print('Direct test stopped at first contact. No grasp attempted.')
                    return
                raise RuntimeError('Unexpected contact')
            if (d.warning.number.any() or not np.isfinite(d.qpos).all()
                    or not np.isfinite(d.qvel).all() or abs(d.time-k*dt) > 1e-8):
                raise RuntimeError('MuJoCo warning or invalid state')
            x, J, H, c = bridge.compute(d)
            pos, normal = disks(d)
            goal = pos - STANDOFF*normal
            z = axes(d)
            # Use MuJoCo ground truth, independent of the C++ position computation.
            actual = np.array([d.site(n).xpos for n in SITES])
            error = np.linalg.norm(actual-goal, axis=1)
            angle = np.rad2deg(np.arccos(np.clip(np.sum(z*normal, axis=1), -1., 1.)))
            base_deg = np.rad2deg(2*np.arccos(np.clip(abs(d.joint('base_free').qpos[3]), 0., 1.)))
            peak_angle = max(peak_angle, base_deg)
            peak_torque = max(peak_torque, np.abs(d.qfrc_actuator[vi]).max())
            peak_speed = max(peak_speed, np.abs(d.qvel[vi]).max())
            margin = min(margin, (d.qpos[qi]-limits[:, 0]).min(), (limits[:, 1]-d.qpos[qi]).min())
            out.writerow([round(d.time, 6), *error, *angle, base_deg, d.ncon, *actual.ravel(), *d.qpos[qi]])
            if k >= count - round(1/dt):
                peak_error = np.maximum(peak_error, error)
            if k in (0, turn_end, round((SWING+APPROACH)/dt), count):
                print(f't={d.time:.3f} s  errors to final setpoints (mm): {error*1000}  axis (deg): {angle}')
            if viewer and k % 4 == 0:
                if not viewer.is_running():
                    print('Viewer closed early.')
                    return
                viewer.sync()
                time.sleep(max(0., start+d.time-time.monotonic()))
            if k == count:
                break
            # Eliminate base acceleration/velocity for the zero-external-wrench,
            # initially stationary servicer. The two arms are coupled through H.
            B = np.linalg.solve(H[:6, :6], H[:6, 6:])
            if k < turn_end:
                s, ds, dds = quintic(k*dt, SWING)
                q_delta = q_end-q_start
                reduced_mass = H[6:, 6:] - H[6:, :6] @ B
                tau = reduced_mass[:, cols] @ (dds*q_delta) + c[6:] - B.T @ c[:6]
                # Convert the feedforward and desired velocity to position units.
                ctrl = q_start + s*q_delta + (kv*ds*q_delta + tau[cols])/kp
            else:
                if k == turn_end:
                    x0, z0 = x.copy(), z.copy()
                s, ds, _ = quintic(k*dt-SWING, APPROACH)
                dx, dz = goal-x0, normal-z0
                vp = ds*dx + 2.*(x0+s*dx-x)
                vz = ds*dz + 2.*(z0+s*dz-z)
                Jfree = J[:, 6:] - J[:, :6] @ B
                rate = solve_task(Jfree[:, cols], z, vp, vz, .02)
                ctrl = d.qpos[qi] + (kv/kp)*np.clip(rate, -.45, .45)
            d.ctrl[ai] = np.clip(ctrl, low, high)
            mj.mj_step(m, d)
    print('last 1 s peak position errors (mm):', peak_error*1000)
    print(f'peak base rotation {peak_angle:.5f} deg, min arm joint margin {margin:.4f} rad')
    print(f'peak joint speed {peak_speed:.5f} rad/s, peak actuator torque {peak_torque:.4f} Nm')
    if direct:
        raise RuntimeError('Expected early contact was not reproduced')
    if max(peak_error) > .001 or max(angle) > .1 or margin <= 0:
        raise RuntimeError('Pre-grasp acceptance criteria failed')
    print(f'PASS: {count} steps, no modeled contacts, warnings or arm limit violations.')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--viewer', action='store_true', help='Use only with a graphical display')
    cli.add_argument('--direct', action='store_true', help='Reproduce and stop at early contact')
    args = cli.parse_args()
    m = mj.MjModel.from_xml_path(str(PATH))
    d = home(m)
    viewer = nullcontext(None)
    if args.viewer:
        from mujoco import viewer as gui
        viewer = gui.launch_passive(m, d)
    with Bridge(m) as bridge, viewer as v:
        if v:
            with v.lock():
                v.cam.lookat[:] = (1.25, 0., 0.)
                v.cam.distance, v.cam.azimuth, v.cam.elevation = 5., 145., -28.
        simulate(m, d, bridge, v, args.direct)


if __name__ == '__main__':
    main()
