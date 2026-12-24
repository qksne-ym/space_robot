"""Offline geometry and sign checks, including independently known arm poses."""
from time import perf_counter_ns
import unittest

import mujoco as mj
import numpy as np

from check.model import ARMS, PATH, home
from vision_grasp.config.settings import FINGERS
from vision_grasp.control.visual_servo import qp
from vision_grasp.planning.collision import CollisionGuard
from vision_grasp.planning.trajectory import Quintic
from vision_grasp.sim.extended import enable_extended

P = np.array([2.65, 0., 0.])
R = np.eye(3)
# Offline regression fixtures from check.demo.endpoint at three distances.
# Tests don't call the controller or generate an endpoint from online truth.
TURN = [-.13300716,.02201550,-.43987139,1.82737112,-.00964284,3.37823649,0.,
         .57617067,-.17991540,.78320230,1.67335648,-.13000225,3.37045868,0.]
DIRECT = [-.11710097,.04311319,-.4438628,1.71726167,-.01861696,3.24909955,0.,
           .57840407,-.16512918,.78136446,1.55368268,-.11660924,3.24156391,0.]
GRASP = [-.09576357,.03802186,-.46612117,1.52367248,-.01714099,3.06051174,0.,
          .60636129,-.17153045,.78102446,1.35856389,-.12094130,3.05242631,0.]


class TestCollision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = m = mj.MjModel.from_xml_path(str(PATH))
        cls.guard = CollisionGuard(m)
        cls.ia = [m.joint(n).qposadr[0] for n in ARMS]
        cls.va = [m.joint(n).dofadr[0] for n in ARMS]
        cls.fi = [m.joint(n).qposadr[0] for n in FINGERS]
        cls.fv = [m.joint(n).dofadr[0] for n in FINGERS]

    def setUp(self):
        self.d = home(self.m)
        self.q = self.d.qpos[:27].copy()

    def test_planning_scene_is_private(self):
        """Holding observations fixed makes arbitrary hidden poses irrelevant."""
        m, d = self.m, self.d
        np.testing.assert_allclose(m.geom("target_panel_plus_1_cells").size, [.3, .28, .003])
        self.q[self.ia] = GRASP
        first = self.guard.check(self.q, P, R)
        untouched = d.qpos.copy()
        d.qpos[27:30] = [1.56, .25, -.4]
        d.qpos[34:] = [1.4, 2.1, -2.3, .5, 1.5, -.45]
        mj.mj_forward(m, d)
        self.assertFalse(np.allclose(d.qpos, untouched))
        hidden_changed = d.qpos.copy()
        after = self.guard.check(self.q, P, R)
        np.testing.assert_array_equal(d.qpos, hidden_changed)
        np.testing.assert_allclose(first.A, after.A)
        np.testing.assert_allclose(first.b, after.b)
        self.assertEqual(first.pair, after.pair)
        with self.assertRaises(ValueError):
            self.guard.check(d.qpos, P, R)  # full state not accepted
        for bad in (np.zeros((3, 3)), np.diag([1., 1., -1.])):
            with self.assertRaises(ValueError):
                self.guard.clear(self.q, P, bad)

    def test_nominal_turn_and_shortcut(self):
        """Both terminal poses are clear. Only one approach passes the sweep."""
        end = self.q.copy()
        for goal, ok in [(TURN, True), (DIRECT, False)]:
            path = Quintic(.4, 5.4, self.q[self.ia], np.array(goal))
            end[self.ia] = goal
            self.assertTrue(self.guard.clear(end, P, R))
            valid = self.guard.path_clear(self.q, path, .4, 5.4, P, R, np.zeros(3), np.zeros(3))
            self.assertEqual(valid, ok)
        # Recreate an early disk collision at 73% of the direct turn.
        end[self.ia] = path.at(.4 + .73*5.4)[0]
        result = self.guard.check(end, P, R)
        self.assertFalse(result.safe)
        self.assertIn("target_left_capture_disk", result.pair)
        self.assertLess(result.distance, 0.)

    def test_qp_slows_before_collision(self):
        path = Quintic(.4, 5.4, self.q[self.ia], np.array(DIRECT))
        self.q[self.ia], desired, _ = path.at(.4+.69*5.4)
        nearby = self.guard.check(self.q, P, R)
        self.assertTrue(nearby.safe)
        self.assertGreater((nearby.b-nearby.A @ desired).max(), .05)
        speed = np.full(14, 1.55)
        applied = qp(np.eye(14), desired, -speed, speed, nearby)
        self.assertGreaterEqual(np.min(nearby.A @ applied-nearby.b), -1e-8)
        self.assertTrue(np.all(np.abs(applied) <= speed + 1.e-8))

    def test_velocity_damper_matches_finite_differences(self):
        """Include all moving parts in the derivative, in their own frames."""
        d = self.d
        d.qpos[self.ia] = GRASP
        d.qpos[self.fi] = .135
        d.qpos[27:30] += [.001, -.003, 0.]
        mj.mju_quatIntegrate(d.qpos[30:34], np.array([.008, .003, .006]), 1.)
        d.qvel[:32] = np.random.default_rng(15).uniform(-.08, .08, 32)
        mat = np.empty(9)
        mj.mju_quat2Mat(mat, d.qpos[30:34])
        target_R = mat.reshape(3, 3)
        g = self.guard
        o = g.check(d.qpos[:27], d.qpos[27:30], target_R, d.qvel[26:29],
                    target_R @ d.qvel[29:32], base_vel=d.qvel[:6], finger_vel=d.qvel[self.fv])
        i = o.names.index('left_finger1_pad / target_left_capture_disk')
        expected = o.A[i] @ d.qvel[self.va] - o.b[i] + g.gain * (o.margins[i]-o.gaps[i])

        def gap(dt):
            q = d.qpos.copy()
            mj.mj_integratePos(self.m, q, d.qvel, dt)
            mj.mju_quat2Mat(mat, q[30:34])
            z = g.check(q[:27], q[27:30], mat)
            return z.gaps[z.names.index(o.names[i])]

        h = 1e-4
        measured = (gap(h) - gap(-h))/(2*h)
        self.assertGreater(abs(measured), .001)
        self.assertAlmostEqual(expected, measured, delta=2e-5)

    def test_only_matched_pads_may_touch(self):
        self.q[self.ia] = GRASP
        self.q[self.fi] = .257
        o = self.guard.check(self.q, P, R)
        self.assertTrue(o.collision)
        self.assertFalse(self.guard.clear(self.q, P, R))
        active = [s for s, gap in zip(o.names, o.gaps) if gap < 0]
        self.assertEqual(len(active), 6)
        self.assertTrue(all('_pad / target_' in s for s in active))
        self.assertTrue(self.guard.check(self.q, P, R, allow_pads=True).safe)
        self.assertTrue(self.guard.clear(self.q, P, R, allow_pads=True))
        # Move the right disk to the left tool. The permission is side-specific.
        wrong = self.guard.check(self.q, P + [0., .58, 0.], R, allow_pads=True)
        self.assertTrue(any('left_finger' in n and '_pad / target_right_capture_disk' in n
                            and gap < 0 for n,gap in zip(wrong.names, wrong.gaps)))
        # Closing the shanks through the rim must still be detected.
        self.q[self.fi] = .35
        err = self.guard.check(self.q, P, R, allow_pads=True)
        self.assertTrue(err.collision)
        self.assertIn('_tip#', err.pair)
        self.assertFalse(self.guard.clear(self.q, P, R, allow_pads=True))

    def test_self_bus_wings_and_cross_arm(self):
        # Deterministic regression fixtures from a sweep with RNG seed 334.
        for pair, pose in [
            ('left_link1#5 / right_finger3_tip#65',
             [2.108,.462,1.806,2.484,-2.223,.893,2.988,-1.909,1.693,1.808,-.725,.156,.602,2.234]),
            ('bus / left_link4#12',
             [-1.847,-2.304,.612,.573,-1.393,1.756,1.413,-2.394,1.154,-1.881,-.075,-.808,-.806,-.314]),
            ('solar_left / left_finger1_root#24',
             [-.632,2.174,.104,-.87,2.942,-.098,1.503,1.592,-2.201,-2.473,-1.165,-.669,-.791,.47]),
        ]:
            self.q[self.ia] = pose
            o = self.guard.check(self.q, [12., 2., 0.], R)
            self.assertLess(o.gaps[o.names.index(pair)], 0.)
        self.q[self.ia] = TURN
        self.q[self.ia[5]] = 3.51
        w = self.guard.check(self.q, P, R)
        self.assertTrue(w.collision)
        self.assertIn("left_palm", w.pair)
        wing = self.guard.check(self.d.qpos[:27], [2.1, 1.4, -.5], R)
        self.assertTrue(wing.collision)
        self.assertIn("target_wing_sweep", wing.pair)

    def test_visual_uncertainty_only_inflates_target_pairs(self):
        self.q[self.ia] = TURN
        result = self.guard.check(self.q, P, R, margin=.010)
        limits = dict(zip(result.names, result.margins))
        self.assertTrue(result.safe)
        self.assertEqual(limits["left_link5#13 / left_link7#17"], .003)
        self.assertEqual(limits["left_link5#13 / left_palm"], .002)
        self.assertEqual(limits["left_link4#12 / left_palm"], .006)
        self.q[self.ia] = GRASP
        result = self.guard.check(self.q, P, R, margin=.010)
        limits = dict(zip(result.names, result.margins))
        self.assertEqual(limits["left_finger1_pad / target_left_capture_disk"], .010)
        self.assertTrue(result.safe)

    def test_fast_check_and_full_constraints_agree(self):
        rng = np.random.default_rng(14)
        for pads in (False, True):
            for i in range(35):
                self.q[self.ia] = GRASP + rng.uniform(-.004, .004, 14)
                self.q[self.fi] = rng.uniform(.0, .30, 6)
                pt = P + rng.uniform(-.012, .012, 3)
                margin = .002 + rng.uniform(0., .007)
                opts = dict(allow_pads=pads, margin=margin)
                o = self.guard.check(self.q, pt, R, **opts)
                self.assertEqual(self.guard.clear(self.q, pt, R, **opts), o.safe)
                self.assertTrue(np.isfinite(o.A).all() and np.isfinite(o.b).all())

    def test_extended_contacts_really_enter_solver(self):
        """Check contact generation, not just collision mask arrays."""
        stock = self.m
        strict = enable_extended(stock)
        np.testing.assert_allclose(stock.body_mass, strict.body_mass)
        np.testing.assert_allclose(stock.body_inertia, strict.body_inertia)
        self.assertEqual(home(strict).ncon, 0)
        for m in [stock, strict]:
            for name, idx, target in [('left_gripper', 1, 'target_left_capture_disk'),
                                      ('left_finger1_tip', 0, 'target_bus')]:
                g = int(m.body(name).geomadr[0]) + idx
                other = m.geom(target).id
                d = home(m)
                # Deliberate penetration test on a separate state only.
                d.qpos[27:30] += d.geom_xpos[g]-d.geom_xpos[other] + [.02, 0., 0.]
                mj.mj_forward(m, d)
                present = any(set(pair) == {g, other} for pair in d.contact.geom)
                self.assertEqual(present, m is strict)
        # In an aligned six-pad pose the strict scene must not create
        # unintended finger-shank, palm or servicing satellite contacts.
        d = home(strict)
        d.qpos[self.ia] = GRASP
        d.qpos[self.fi] = .257
        mj.mj_forward(strict, d)
        self.assertEqual(d.ncon, 6)
        for pair in d.contact.geom:
            self.assertTrue(any(strict.geom(i).name.endswith('_pad') for i in pair))


def benchmark(samples=700):
    """Empirical milliseconds on this machine. Not a hard deadline test."""
    model = mj.MjModel.from_xml_path(str(PATH))
    guard, d = CollisionGuard(model), home(model)
    indices = [model.joint(n).qposadr[0] for n in ARMS]
    fingers = [model.joint(n).qposadr[0] for n in FINGERS]
    for name, endpoint in [('home', None), ('turn', TURN), ('direct', DIRECT), ('grasp', GRASP)]:
        if endpoint is not None:
            d.qpos[indices] = endpoint
        if name == 'grasp':
            d.qpos[fingers] = .257
        times = []
        for _ in range(samples):
            start = perf_counter_ns()
            result = guard.check(d.qpos[:27], P, R, allow_pads=name=='grasp')
            times.append((perf_counter_ns()-start)/1e6)
        print(name, len(result.names), 'rows, P50/P95/P99/max ms',
              np.round(np.percentile(times, [50,95,99,100]), 4))


if __name__ == '__main__':
    unittest.main()
