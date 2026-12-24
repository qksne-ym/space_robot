"""Numerical regressions for the ten-task free-floating servo."""
from time import perf_counter_ns
from types import SimpleNamespace
import unittest

import mujoco as mj
import numpy as np

from check.model import PATH, home
from vision_grasp.config.settings import SITES
from vision_grasp.control.arm_controller import Arms
from vision_grasp.control.redundancy_control import RedundantArms
from vision_grasp.control.singularity_avoidance import damping, posture_rate
from vision_grasp.control.visual_servo import task_matrix
from vision_grasp.planning.manipulability import decompose, merit, sigma10
from vision_grasp.sim.world import open_bridge


# Nominal standoff geometry. Mirrored elbow poses are deliberately asymmetric.
POSE = np.array([-.11710097,.04311319,-.44386280,1.71726167,-.01861696,3.24909955,0.,
                  .57840407,-.16512918,.78136446,1.55368268,-.11660924,3.24156391,0.])


def observation(model, d, t=0.):
    mj.mj_fwdKinematics(model, d)
    axes = np.stack([d.site(name).xmat.reshape(3,3)[:,2] for name in SITES])
    return SimpleNamespace(qpos=d.qpos[:27].copy(), qvel=d.qvel[:26].copy(), z=axes, time=t)


class TestSpectrum(unittest.TestCase):
    def test_actual_loss_of_one_direction(self):
        # Six identity twist rows per arm, but roll around z is free.
        J = np.eye(12,14)
        z = np.array([[0.,0.,1.],[0.,0.,1.]])
        self.assertEqual(sigma10(J,z), .25)
        self.assertEqual(np.linalg.matrix_rank(task_matrix(J,z)), 10)
        J[0] = 0.
        self.assertEqual(sigma10(J,z), 0.)
        A, s, N = decompose(J,z)
        self.assertEqual(N.shape, (14,4))
        np.testing.assert_allclose(A@N, 0., atol=1e-13)
        self.assertTrue(np.isfinite(merit(s)))

    def test_smooth_damping_and_limits(self):
        values = np.array([damping(s) for s in np.linspace(0.,.1,501)])
        self.assertTrue(np.all(np.diff(values) <= 0.))
        np.testing.assert_allclose(values[[0,-1]], [.023,.006])
        rates = posture_rate(np.zeros(3), np.array([-.95,0.,.95]), np.tile([-1.,1.], (3,1)))
        self.assertGreater(rates[0], 0.)
        self.assertEqual(rates[1], 0.)
        self.assertAlmostEqual(rates[0], -rates[2])


class TestRedundancy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = mj.MjModel.from_xml_path(str(PATH))
        context = open_bridge(cls.m)
        cls.bridge = context.__enter__()
        cls.addClassCleanup(context.__exit__, None, None, None)

    def setUp(self):
        a = self.a = RedundantArms(self.m, self.bridge, .005)
        d = self.d = home(self.m)
        d.qpos[a.qi] = POSE
        self.obs = observation(self.m, d)
        a.update(self.obs)
        self.zero = np.zeros((2,3))

    def test_spectrum_invariance_and_null_basis(self):
        a = self.a
        A, s, N = decompose(a.Jfree, a.z)
        self.assertAlmostEqual(sigma10(a.Jfree,a.z), a.sigma)
        np.testing.assert_allclose(N.T@N, np.eye(4), atol=1e-13)
        np.testing.assert_allclose(A@N, 0., atol=1e-13)
        np.testing.assert_allclose(N@N.T, np.eye(14)-np.linalg.pinv(A)@A, atol=1e-12)
        self.d.qpos[:7] = [.18,.05,-.1,.5,-.5,.5,.5]
        a.update(observation(self.m, self.d))
        self.assertAlmostEqual(a.sigma, s[-1], places=11)

    def test_fast_projected_gradient_matches_all_14_mnplt_partials(self):
        # Compare different dynamics implementations, sites and derivative bases.
        a, d = self.a, self.d
        d.qpos[a.fi] = np.linspace(.15,.62,6)
        d.qpos[3:7] = [.5,.5,-.5,.5]
        obs = observation(self.m, d)
        a.update(obs)
        untouched = obs.qpos.copy()
        P = a.basis@a.basis.T
        g = a.objective.projected_gradient(obs.qpos, a.basis)
        np.testing.assert_array_equal(obs.qpos, untouched)
        self.assertFalse(np.shares_memory(obs.qpos,a.objective.d.qpos))
        with self.assertRaises(ValueError):
            a.objective.projected_gradient(d.qpos, a.basis)

        reference = Arms(self.m, self.bridge, .005)
        def value(q):
            d.qpos[a.qi] = q
            reference.update(observation(self.m, d))
            return merit(np.linalg.svd(task_matrix(reference.Jfree,reference.z),compute_uv=False))
        self.assertAlmostEqual(a.objective.value(a.q), value(a.q), delta=2e-8)
        step = 2.e-5
        full = np.array([(value(a.q+e)-value(a.q-e))/(2*step) for e in step*np.eye(14)])
        np.testing.assert_allclose(g, P@full, atol=1e-7, rtol=1e-5)
        self.assertGreater(value(a.q+.01*g),value(a.q))

    def test_fresh_projection_and_gradient_reuse(self):
        a = self.a
        for i in range(11):
            self.d.qpos[a.qi[0]] += .001
            a.update(observation(self.m, self.d, .005*i))
            a.servo(self.zero,self.zero,None)
            self.assertEqual(a.gradient_updates, 1 if i<10 else 2)
            self.assertGreater(np.linalg.norm(a.secondary), 1.e-4)
            np.testing.assert_allclose(a.A@a.secondary, 0., atol=1.e-13)
            self.assertTrue(a.gradient @ a.secondary > 0.)

    def test_guard_and_reference_bounds_remain_hard(self):
        a = self.a
        guard = SimpleNamespace(A=np.eye(1,14), b=np.array([.020]))
        previous = a.rate.copy()
        a.servo(self.zero,self.zero,guard)
        self.assertEqual(a.fails, 0)
        self.assertGreaterEqual(a.rate[0], .020-1e-8)
        self.assertLessEqual(np.max(np.abs(a.rate-previous)), .025+1e-8)
        guard.b[0] = 2.
        a.servo(self.zero,self.zero,guard)
        self.assertEqual(a.fails,1)
        np.testing.assert_array_equal(a.rate, np.zeros(14))

    def test_contact_and_disabled_mode_match_v1(self):
        a = self.a
        old = Arms(self.m,self.bridge,.005)
        old.update(self.obs)
        for enabled, contact in [(False,False),(True,True)]:
            a.optimization = enabled
            args = (self.zero+.003,self.zero,None,contact,
                    np.array([.003,-.004]) if contact else None)
            np.testing.assert_array_equal(a.servo(*args),old.servo(*args))
            np.testing.assert_array_equal(a.rate, old.rate)
        self.assertEqual(a.gradient_updates, 0)


def benchmark(n=1000):
    """Time update + servo only on a fixed observation, with no collision rows."""
    m = mj.MjModel.from_xml_path(str(PATH))
    d = home(m)
    with open_bridge(m) as bridge:
        a = RedundantArms(m,bridge,.005)
        d.qpos[a.qi] = POSE
        obs = observation(m,d)
        zero = np.zeros((2,3))
        buckets = {False:[],True:[]}
        for i in range(50+n):
            obs.time = .005*i
            previous = a.gradient_updates
            start = perf_counter_ns()
            a.update(obs)
            a.servo(zero,zero,None)
            elapsed = (perf_counter_ns()-start)*1e-6
            if i>=50:
                buckets[a.gradient_updates!=previous].append(elapsed)
        for fresh,times in buckets.items():
            print('gradient' if fresh else 'cached',len(times),
                  'P50/P95/P99 ms',np.round(np.percentile(times,[50,95,99]),4))


if __name__ == '__main__':
    unittest.main()
