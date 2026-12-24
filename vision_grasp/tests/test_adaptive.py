"""V2 estimator regression tests for chapter 11."""
from dataclasses import replace
import unittest

import numpy as np

from vision_grasp.estimation.adaptive_filter import AdaptiveFilter
from vision_grasp.estimation.predictor import Estimate, exp, skew
from vision_grasp.estimation.target_filter import Observation
from vision_grasp.estimation.uncertainty import budget, point_covariances, ready
from vision_grasp.perception.vision_receiver import OFFSETS

from vision_grasp.tools.estimate_trials import COV, P0, POS, ROT, V, W, disturbance_trial, startup_trial


class AdaptiveTests(unittest.TestCase):
    def test_startup(self):
        self.assertFalse(ready(None))
        for mm, deg, lo, hi in ((.3, .03, .4, .55), (1., .1, .8, 1.2), (5., 2., 5., 9.)):
            a, b = startup_trial(0, mm, deg)
            self.assertAlmostEqual(a[0], .4)
            self.assertTrue(lo <= b[0] <= hi, b)
            if mm == 5.:
                self.assertLess(b[3], .15 * a[3])

    def test_loss_and_late_frames(self):
        ordered = AdaptiveFilter()
        shuffled = AdaptiveFilter()
        rng = np.random.default_rng(2)
        frames = [Observation(i/20, P0 + V*i/20 + POS*rng.normal(size=3),
                              exp(W*i/20 + ROT*rng.normal(size=3)), COV) for i in range(25)]
        for z in frames:
            self.assertEqual(ordered.observe(z), 'accepted')
        for k in [1, 0, 2, 4, 3, *range(5, 11), 12, 13, 11, *range(14, 25)]:
            self.assertEqual(shuffled.observe(frames[k]), 'accepted')
        a, b = ordered.predict(1.25), shuffled.predict(1.25)
        for name in ('p', 'R', 'v', 'omega', 'cov', 'q_scale', 'r_scale'):
            np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1e-13)
        self.assertTrue(ready(a))
        self.assertFalse(ready(replace(a, age=.31)))
        self.assertFalse(ready(replace(a, streak=4)))
        self.assertEqual(shuffled.observe(frames[-1]), 'duplicate')
        self.assertEqual(shuffled.observe(frames[0]), 'stale')
        z = Observation(1.25, P0 + np.ones(3), np.eye(3), COV)
        self.assertEqual(shuffled.observe(z), 'outlier')
        self.assertFalse(ready(shuffled.predict(1.25)))
        np.testing.assert_array_equal(b.cov, shuffled.predict(1.25).cov)
        self.assertEqual(shuffled.observe(replace(frames[0], t=2.)), 'accepted')
        first = shuffled.predict(2.05)
        self.assertEqual(first.streak, 1)
        self.assertFalse(ready(first))
        np.testing.assert_allclose([first.r_scale, first.q_scale], 1.)

    def test_projection_against_finite_difference(self):
        # All 12 columns are perturbed, including both angular and linear
        # velocities and their correlations. Remove Q to isolate FPF'.
        rng = np.random.default_rng(3)
        U = rng.normal(size=(12, 12))*.001
        P = U @ U.T
        e = Estimate(P0, exp(np.array([.6, -.2, .4])), V, np.array([.1, -.4, .3]),
                     .05, 20, 20, .001, .002, P, 1.)
        h, depth = 2.8, .10
        levers = OFFSETS - np.array([depth, 0., 0.])

        def truth(dx):
            R = exp((e.omega + dx[9:])*h) @ exp(dx[6:9]) @ e.R
            return e.p + dx[:3] + h*(e.v + dx[3:6]) + levers @ R.T

        eps = 1.e-6
        J = np.stack([(truth(dx) - truth(-dx))/(2*eps)
                      for dx in np.eye(12)*eps], axis=-1)
        joint = point_covariances(e, depth, h)
        process = point_covariances(replace(e, cov=np.zeros((12, 12))), depth, h)
        np.testing.assert_allclose(joint - process, J @ P @ J.transpose(0, 2, 1),
                                   rtol=1e-7, atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(process).min(), 0.)
        local = e.ahead(h)[1].T @ joint @ e.ahead(h)[1]
        widths = 3*np.sqrt([np.linalg.eigvalsh(local[:, 1:, 1:]).max(),
                            local[:, 0, 0].max()])
        np.testing.assert_allclose(widths, budget(e, depth, h))
        with self.assertRaises(ValueError):
            budget(e, ahead=-.1)

    def test_correlated_disk_origin(self):
        # A noiseless observed left disk has zero error at that very disk.
        # The recovered body translation and attitude are correlated.
        B = np.zeros((12, 3))
        B[:3], B[6:9] = skew(OFFSETS[0]), np.eye(3)
        e = Estimate(P0, np.eye(3), V, W, .05, 20, 20, .001, .002, B @ B.T*1e-6, 1.)
        C = point_covariances(e, depth=0.)
        np.testing.assert_allclose(C[0], 0., atol=1.e-18)
        self.assertGreater(np.trace(C[1]), 1.e-7)
        self.assertGreater(np.trace(point_covariances(e)[0]), 1.e-10)

    def test_change_detection(self):
        quiet = disturbance_trial(0, 'quiet')
        self.assertEqual(quiet[2, :, 5:7].max(), 1.)
        for case, q, err in [('acceleration', 5, 0), ('spin', 6, 7)]:
            m = disturbance_trial(0, case)[:, 60:140]
            self.assertGreater(m[2, :, q].max(), 10.)
            self.assertLess(m[2, :, err].mean(), .75*m[1, :, err].mean())
        jitter = disturbance_trial(0, 'jitter')[:, 60:140]
        self.assertGreater(np.median(jitter[2, :, 3]), 3.)
        self.assertEqual(jitter[2, :, 5:7].max(), 1.)
        self.assertLess(jitter[2, :, 2].mean(), jitter[1, :, 2].mean())


if __name__ == '__main__':
    unittest.main()
