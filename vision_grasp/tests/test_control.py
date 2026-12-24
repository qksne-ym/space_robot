"""Analytic checks, negative controls and state-transition tests."""
from types import SimpleNamespace
from unittest import TestCase
import numpy as np

from vision_grasp.config.settings import Config,DEPTH
from vision_grasp.control.visual_servo import qp,Infeasible,task_matrix
from vision_grasp.control.gripper_controller import Hands
from vision_grasp.control.admittance import Compliance
from vision_grasp.estimation.predictor import exp
from vision_grasp.sim.world import Touch,World,open_bridge
from vision_grasp.task.grasp_fsm import Grasp
from vision_grasp.planning.grasp_planner import goals
from vision_grasp.planning.collision import CollisionGuard
from vision_grasp.planning.trajectory import Quintic,blend
from vision_grasp.main import run,parse


class Numeric(TestCase):
    def test_replan_preserves_derivatives(self):
        p = Quintic(1.,3.,np.zeros(2),np.array([1.,-2.]))
        start = p.at(2.)
        q = Quintic(2.,4.,start[0],np.ones(2),*start[1:])
        np.testing.assert_allclose(q.at(2.),start)
        for derivative in q.at(6.)[1:]:
            np.testing.assert_allclose(derivative,0.,atol=1e-12)
        np.testing.assert_allclose(q.at(6.)[0],1.)
        self.assertEqual(blend(-.1,2.),(0.,0.,0.))
        self.assertEqual(blend(1.1,1.),(1.,0.,0.))

    def test_moving_goal_finite_difference(self):
        target = SimpleNamespace(p=np.array([2.65,0.,0.]),R=exp(np.array([.06,.18,-.1])),
                    v=np.array([.01,-.02,.005]),omega=np.array([-.02,.04,.05]))
        p,z,v,zdot = goals(target,DEPTH)
        eps = 1e-6
        p1,z1,_,_ = goals(target,DEPTH,eps)
        np.testing.assert_allclose((p1-p)/eps,v,atol=1e-8)
        np.testing.assert_allclose((z1-z)/eps,zdot,atol=1e-8)
        self.assertAlmostEqual(np.linalg.norm(p[0]-p[1]),.58)

    def test_qp_kkt_and_bounds(self):
        guard = SimpleNamespace(A=np.array([[1.,1.]]),b=np.array([1.]))
        x = qp(np.diag([1.,2.]),np.zeros(2),np.zeros(2),np.ones(2),guard)
        np.testing.assert_allclose(x,[2/3,1/3])
        x = qp(np.eye(2),np.zeros(2),np.zeros(2),np.array([.25,1.]),guard)
        np.testing.assert_allclose(x,[.25,.75])
        with self.assertRaises(Infeasible):
            qp(np.eye(2),np.zeros(2),np.zeros(2),np.array([.2,.2]),guard)

    def test_finger_load_is_independent_and_bounded(self):
        hands = Hands(Config())
        tactile = Touch.empty()
        for _ in range(80):
            hands.update(tactile,True)
        tactile.load[0] = 9.
        for _ in range(200):
            hands.update(tactile,True)
        self.assertLess(hands.cmd[0],hands.cmd[1])
        self.assertLessEqual(hands.cmd.max(),.38)
        for _ in range(150):
            hands.update(tactile,False)
        self.assertEqual(hands.cmd.max(),0.)

    def test_admittance_common_differential(self):
        f = Compliance(.005)
        x,_ = f.update(np.ones((2,3)))
        common = x.copy()
        f = Compliance(.005)
        x,_ = f.update(np.array([[1.]*3,[-1.]*3]))
        np.testing.assert_allclose(x[0],-x[1])
        self.assertTrue((x[0]<common[0]).all())
        for _ in range(300):
            x,v = f.update(1e4*np.ones((2,3)))
        self.assertLessEqual(abs(x).max(),.004)
        self.assertLessEqual(abs(v).max(),.012)

    def test_unit_conversions(self):
        cfg = parse(['--omega','90','0','-90','--velocity','0','10','0','--delay-ms','150'])
        np.testing.assert_allclose(cfg.velocity,[0,.01,0])
        np.testing.assert_allclose(cfg.rotation,[np.pi/2,0,-np.pi/2])
        self.assertEqual(cfg.delay,.15)


class Boundary(TestCase):
    def test_blind_cannot_use_target_truth(self):
        r = run(Config(drop=1.,timeout=.3,detail=False))
        self.assertFalse(r['success'])
        self.assertEqual(r['events'],[])
        self.assertEqual(r['attempts'],0)
        self.assertIsNone(r['first_contact_s'])

    def test_unreachable_is_rejected(self):
        r = run(Config(offset=(2.,0.,0.),timeout=1.,detail=False))
        self.assertFalse(r['success'])
        self.assertEqual(r['events'][-1]['stage'],'ABORT')
        self.assertEqual(r['attempts'],0)

    def test_state_contains_only_servicer(self):
        world = World(Config())
        o = world.sense()
        self.assertEqual((len(o.qpos),len(o.qvel)),(27,26))
        self.assertFalse(np.shares_memory(o.qpos,world.d.qpos))
        old = o.qpos.copy()
        world.d.qpos[27] += .5
        np.testing.assert_array_equal(o.qpos,old)

    def test_overload_releases_and_withdraws(self):
        cfg = Config()
        w = World(cfg)
        obs = w.sense()
        est = SimpleNamespace(p=np.array([2.65,0.,0.]),R=np.eye(3),v=np.zeros(3),omega=np.zeros(3),
            sigma_p=.0003,sigma_r=.0003,age=0.,count=30,streak=30)
        with open_bridge(w.m) as b:
            policy = Grasp(cfg,w.m,b,CollisionGuard(w.m))
            policy.enter('CLOSE','test')
            policy.depth = DEPTH
            policy.hands.cmd.fill(.285)
            obs.touch.load[1] = 25.
            _,fingers = policy.tick(obs,est)
            self.assertEqual(policy.stage,'RELEASE')
            self.assertTrue((fingers<.285).all())
            obs.touch.load.fill(0.)
            for i in range(1,135):
                obs.time = i*.005
                policy.tick(obs,est)
            self.assertEqual(policy.stage,'RETREAT')
            self.assertEqual(policy.hands.cmd.max(),0.)

    def test_measurement_loss_in_contact_does_not_open_hand(self):
        w=World(Config())
        obs=w.sense()
        est=SimpleNamespace(p=np.array([2.65,0.,0.]),R=np.eye(3),v=np.zeros(3),
             omega=np.zeros(3),sigma_p=.0003,sigma_r=.0003,age=.5,count=20,streak=0)
        with open_bridge(w.m) as b:
            policy=Grasp(w.cfg,w.m,b,CollisionGuard(w.m))
            policy.hands.cmd.fill(.29)
            policy.hands.filtered.fill(4.)
            obs.touch.load.fill(4.)
            policy.enter('HOLD','test')
            for i in range(80):
                obs.time=i*.005
                _,f=policy.tick(obs,est)
            self.assertEqual(policy.stage,'HOLD')
            np.testing.assert_allclose(f,.29)

    def test_pre_alignment_contact_never_advances_to_standoff(self):
        w = World(Config())
        obs = w.sense()
        obs.touch.load[0] = 1.
        with open_bridge(w.m) as b:
            for stage in ('SEARCH','TURN','MATCH','SYNC','LOST'):
                policy = Grasp(w.cfg,w.m,b,CollisionGuard(w.m))
                policy.enter(stage,'test')
                cmd,hand = policy.tick(obs,None)
                self.assertEqual(policy.stage,'ABORT')
                np.testing.assert_array_equal(cmd,policy.arms.q)
                self.assertEqual(hand.max(),0.)

    def test_retreat_stops_when_vision_expires(self):
        w = World(Config())
        obs = w.sense()
        with open_bridge(w.m) as b:
            policy = Grasp(w.cfg,w.m,b,CollisionGuard(w.m))
            policy.enter('RETREAT','test')
            cmd,hand = policy.tick(obs,None)
            self.assertEqual(policy.stage,'ABORT')
            np.testing.assert_array_equal(cmd,policy.arms.q)
            self.assertEqual(hand.max(),0.)
