"""Regressions for V2's feed, planning handoff and end-to-end behavior."""
from dataclasses import replace
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from vision_grasp.config.settings import Config, DEPTH
from vision_grasp.control.adaptive_approach import Approach, safe_fraction
from vision_grasp.estimation.contact_update import ContactUpdate
from vision_grasp.estimation.predictor import Estimate
from vision_grasp.planning.collision import CollisionGuard
from vision_grasp.planning.grasp_planner import goals, OFFSETS
from vision_grasp.planning.intercept_optimizer import LEAD, TIMES, WindowPlanner, search
from vision_grasp.planning.reachability import Preview
from vision_grasp.planning.rolling_optimizer import FeedMPC
from vision_grasp.sim.world import World
from vision_grasp.task.safety_monitor import SafetyMonitor


def forecast():
    return Estimate(np.array([2.65, 0., 0.]), np.eye(3), np.array([0., .020, 0.]),
                    np.zeros(3), .05, 8, 8, .0002, .0004, 1.e-8*np.eye(12), .4)


class TestFeed(unittest.TestCase):
    def test_worst_bound(self):
        nominal = dict(lat=0., axial=0., angle=0., speed=0., sigma=.10, width=(0., 0.), clear=True)
        self.assertEqual(safe_fraction(**nominal), 1.)
        for k,v in dict(lat=.003, axial=.004, angle=np.deg2rad(3), speed=.025,
                        sigma=.005, width=(.016, 0.), clear=False).items():
            self.assertEqual(safe_fraction(**{**nominal, k:v}), 0., k)
        self.assertAlmostEqual(safe_fraction(**{**nominal, 'lat':.002}), .5)

    def test_feed_model_and_hard_stop_between_mpc_updates(self):
        m = FeedMPC()
        a = m.command(0., np.zeros(2), np.full(2,.04), .04, 1., 1.)
        self.assertAlmostEqual(a, 1.)
        self.assertLess(m.predicted_mm, 1e-10)
        self.assertEqual(m.command(.005, np.zeros(2), np.zeros(2), .04, 0., 1.), 0.)
        self.assertEqual(m.calls, 1)
        b = m.command(.05, np.ones(2)*.002, np.zeros(2), .04, 1., 1.)
        self.assertLess(b, .6)
        self.assertGreater(b, .4)
        self.assertEqual(m.calls, 2)
        # Compare the condensed tracking prediction against an explicit rollout.
        v = lag = 0.
        for k,c in enumerate(m.u):
            v = .45*v + .55*c
            lag += (c-v)*m.step
            self.assertAlmostEqual((m.pred@m.u)[k], lag, places=12)

    def test_schedule(self):
        for tm in TIMES:
            self.assertAlmostEqual(tm.distance(tm.turn, .15, DEPTH), .15)
            self.assertAlmostEqual(tm.distance(tm.turn+tm.match, .15, DEPTH), .1)
            self.assertAlmostEqual(tm.distance(tm.close, .15, DEPTH), DEPTH)


class TestGuidance(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(detail=False)
        self.w = World(self.cfg)
        self.obs = self.w.sense()
        self.e = forecast()

    def test_monitor_detects_second_sample_and_reuses_only_for_50ms(self):
        guard = Mock()
        guard.clear.side_effect = [True, False, True, True]
        m = SafetyMonitor(self.w.m, guard)
        self.assertFalse(m.forecast(self.obs, self.e))
        self.assertFalse(m.forecast(replace(self.obs, time=.045), self.e))
        self.assertEqual(guard.clear.call_count, 2)
        calls = guard.clear.call_args_list
        for call,h in zip(calls,(.15,.30)):
            np.testing.assert_allclose(call.args[1], self.e.ahead(h)[0])
            self.assertFalse(call.kwargs['allow_pads'])
        self.assertTrue(m.forecast(replace(self.obs, time=.05), self.e))

    def test_worse_hand_stops_both_and_recovery_is_rate_limited(self):
        guard = Mock()
        guard.clear.return_value = True
        app = Approach(self.w.m, guard, True)
        x,z,v,_ = goals(self.e, .1, .005)
        arms = SimpleNamespace(x=x.copy(), z=z, vel=v, sigma=.1)
        def update(t):
            return app.update(replace(self.obs, time=t), self.e, arms, .1, .01, (0.,0.), 1., .005)
        arms.x[1,1] -= .006
        self.assertEqual(update(0.), 0.)
        self.assertFalse(app.abort)
        self.assertEqual(app.realignments, 1)
        arms.x[:] = x
        self.assertLessEqual(update(.05), .03)
        arms.x[1,1] += .011
        self.assertEqual(update(.055), 0.)
        self.assertEqual(app.abort, 'lost approach margin')

    def test_tactile_correction_only_uses_consistent_pads(self):
        c = ContactUpdate(self.w.m)
        self.assertIs(c.correct(self.obs, self.e), self.e)
        self.obs.touch.load[0] = 1.
        self.assertIs(c.correct(self.obs, self.e), self.e)
        # Deliberately model a single sidewall residual of +2 mm.
        p = c.d.geom_xpos[c.pads[0]].copy() - OFFSETS[0] - np.array([0.,.068,0.])
        e = replace(self.e, p=p)
        out = c.correct(self.obs, e)
        self.assertAlmostEqual(out.p[1]-p[1], .002/1.02)
        self.assertEqual(c.count, 1)
        self.assertLess(c.peak, .002)
        np.testing.assert_array_equal(e.p,p)
        self.assertIs(c.correct(self.obs, self.e), self.e)

    def test_selection_and_discard_at_the_handoff(self):
        opt = SimpleNamespace(distance=.15, timing=TIMES[1], turn=SimpleNamespace(p=np.zeros(14)))
        arms = SimpleNamespace(q=np.zeros(14))
        w = WindowPlanner(self.w.m, arms, CollisionGuard(self.w.m), self.cfg, False)
        w.deadline, w.target = LEAD, self.e
        e = replace(self.e, p=self.e.ahead(LEAD)[0])
        exact = replace(self.obs, time=LEAD)
        for obs, estimate, expected in [
                (replace(exact,time=LEAD-.005),e,'waiting'),
                (exact,e,'selected'), (exact,None,'expired'),
                (replace(exact,time=LEAD+.005),e,'expired'),
                (exact,replace(e,p=e.p+[0.,.046,0.]),'expired')]:
            w.pending = (opt, {})
            self.assertEqual(w.poll(obs, estimate), expected)
        self.assertEqual(w.invalidated, 3)
        self.assertEqual(w.updates, 1)

    def test_preview_has_private_data_and_no_target_state(self):
        pv = Preview(self.w.m)
        self.assertEqual(len(self.obs.qpos),27)
        self.assertEqual(len(self.obs.qvel),26)
        self.assertIsNot(self.w.m, pv.m)
        self.assertIsNot(self.w.d, pv.d)
        q = self.w.d.qpos.copy()
        v = self.w.d.qvel.copy()
        option, report = search(pv, self.obs, self.e, LEAD, 5., DEPTH)
        self.assertIsNotNone(option)
        self.assertEqual(report['attempted'], 24)
        self.assertEqual(report['selected']['samples'], 21)
        np.testing.assert_array_equal(self.w.d.qpos, q)
        np.testing.assert_array_equal(self.w.d.qvel, v)
        self.assertEqual(self.w.m.opt.timestep, .005)

    def test_no_observations_and_outside_workspace(self):
        from vision_grasp.v2 import run
        for change in (dict(drop=1.), dict(offset=(2.,0.,0.))):
            r=run(replace(self.cfg,timeout=1.,**change))
            self.assertFalse(r['success'])
            self.assertFalse(r['early_contact'])
            self.assertIsNone(r['first_contact_s'])
            self.assertEqual(r['events'][-1]['stage'], 'ABORT')
            self.assertEqual(r['planning_jobs'], [])

    @unittest.skipUnless(os.environ.get('FULL_GRASP_TESTS')=='1', 'slow contact trials')
    def test_stress_examples(self):
        from vision_grasp.evaluation.benchmark_v2 import CONFIGS
        from vision_grasp.v2 import run
        for case in ('v20','yaw1','noise5','yaw3'):
            with self.subTest(case=case):
                r=run(replace(CONFIGS[case], seed=0))
                self.assertEqual(r['success'],case!='yaw3',r['failure'])
                self.assertFalse(r['early_contact'])
                self.assertFalse(r['unexpected_contacts'])
                if case=='yaw3':
                    self.assertIsNone(r['first_contact_s'])
                    self.assertIsNone(r['planning_jobs'][-1]['selected'])
                else:
                    self.assertGreater(r['mpc_updates'], 0)
                    self.assertGreaterEqual(r['six_pad_s'], 4.95)
                if case=='noise5':
                    self.assertGreater(r['tactile_updates'], 0)


if __name__=='__main__':
    unittest.main()
