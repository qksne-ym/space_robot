"""Integration checks use a real offscreen renderer and real local ZeroMQ sockets."""
import json
import time
import unittest
from uuid import uuid4

import mujoco as mj
import numpy as np

from check.model import home
from vision_grasp.sim.camera import Frame, RGBDCamera, R_BC, P_BC, load_model
from vision_grasp.perception.image_benchmark import error, stage_occlusion
from vision_grasp.perception.image_pose import estimate_pose
from vision_grasp.perception.image_stream import ImagePublisher, ImageSubscriber, decode


class ImagePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_model()
        cls.cam = RGBDCamera(cls.m)
        cls.addClassCleanup(cls.cam.close)

    def test_intrinsic_extrinsic_depth(self):
        d = home(self.m)
        frame = self.cam.capture(d, 7, 'test')
        self.assertEqual(frame.meta['episode'], 'test')
        self.assertEqual(frame.meta['seq'], 7)
        self.assertEqual(frame.depth.shape,(480,640))
        self.assertEqual(frame.rgb.dtype, np.uint8)
        np.testing.assert_allclose(d.cam_xpos[0], P_BC)
        np.testing.assert_allclose(d.cam_xmat[0].reshape(3,3)@np.diag([1,-1,-1]), R_BC, atol=1e-10)
        # Camera to the front surface of the raised gold panel.
        self.assertAlmostEqual(frame.depth[240,320], 2.65-.552-.006-.92, places=5)
        packet = estimate_pose(frame)
        self.assertTrue(packet['valid'])
        self.assertLess(error(self.m,d,packet)['body_mm'], .1)

    def test_occluded_rotated(self):
        d = home(self.m)
        d.joint('target_free').qpos[:3] += [.01,.02,-.015]
        mj.mju_quatIntegrate(d.joint('target_free').qpos[3:], np.array([.03,-.04,.025]),1.)
        mj.mj_forward(self.m,d)
        stage_occlusion(self.m,d)
        d.time = .3
        frame = self.cam.capture(d, 8)
        # In this fixture the hands are actually touching both disks.
        self.assertGreaterEqual(d.ncon, 6)
        packet = estimate_pose(frame)
        self.assertTrue(packet['valid'])
        self.assertEqual(packet['capture_ns'],300000000)
        err = error(self.m,d,packet)
        self.assertLess(err['disk_mm'], 1.)
        self.assertLess(err['angle_deg'], .1)

    def test_target_lost(self):
        frame = self.cam.capture(home(self.m), 12)
        for rgb, z in ((frame.rgb, np.zeros_like(frame.depth)),
                       (np.zeros_like(frame.rgb), frame.depth)):
            pkt = estimate_pose(Frame(frame.meta, rgb, z))
            self.assertFalse(pkt['valid'])
            self.assertEqual(pkt['poses'], [])

    def test_transport(self):
        frame = self.cam.capture(home(self.m), 20)
        with self.assertRaises(ValueError):
            decode([json.dumps(frame.meta).encode(), b'', b''])
        ep = 'inproc://image-test-'+uuid4().hex
        pub = ImagePublisher(ep)
        sub = ImageSubscriber(ep)
        self.addCleanup(pub.close)
        self.addCleanup(sub.close)
        deadline = time.monotonic()+2.
        received = None
        while received is None and time.monotonic()<deadline:
            pub.send(frame)
            received = sub.latest(50)
        self.assertIsNotNone(received)
        self.assertEqual(frame.meta, received.meta)
        np.testing.assert_array_equal(frame.rgb, received.rgb)
        np.testing.assert_array_equal(frame.depth, received.depth)
        self.assertTrue(estimate_pose(received)['valid'])


if __name__ == '__main__':
    unittest.main()
