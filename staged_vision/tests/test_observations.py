"""Unit tests with the archived first frame and synthetic geometry perturbations."""

import json
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from staged_vision.detector import detect, measure
from staged_vision.fusion import fuse
from staged_vision.phases import Phase
from vision_grasp.estimation.predictor import from_xyzw
from vision_grasp.perception.vision_receiver import OFFSETS, VisionReceiver
from vision_grasp.sim.camera import P_BC, R_BC, Frame


def frame():
    path = Path(__file__).resolve().parents[2] / "vision_grasp/results/v2/live/frame.npz"
    with np.load(path) as data:
        return Frame(json.loads(str(data["meta"])), data["rgb"], data["depth"])


class TestDetector(unittest.TestCase):
    def test_front_cap_offset_and_sign(self):
        packet = detect(frame())
        self.assertTrue(packet["valid"])
        for side, x in (("L", -0.29), ("R", 0.29)):
            disk = packet["disk_features"][side]
            self.assertGreater(disk["quality"], 0.9)
            np.testing.assert_allclose(disk["p_m"], (x, 0.2, 1.1), atol=0.0005)
            self.assertGreater(disk["normal"][2], 0.999)

    def test_roi_prior_is_not_a_measurement(self):
        image = frame()
        K = np.array(image.meta["K"])
        actual = np.array([-0.29, 0.2, 1.1])
        biased = actual + [0.004, -0.003, 0.002]
        disk = measure(image, K, biased, np.array([0, 0, 1]))
        np.testing.assert_allclose(disk["p_m"], actual, atol=0.0005)

    def test_tilted_cap_with_perspective(self):
        image = frame()
        K = np.array(image.meta["K"])
        normal = np.array([0.24, 0.32, np.sqrt(0.84)])
        actual = np.array([0.2, -0.17, 1.05])
        front = actual - 0.011 * normal
        v, u = np.indices(image.depth.shape)
        rays = np.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)), -1)
        depth = (front @ normal) / (rays @ normal)
        cap = np.linalg.norm(rays * depth[..., None] - front, axis=-1) <= 0.052
        image.rgb.fill(0)
        image.depth.fill(1.5)
        image.rgb[cap] = 185
        image.depth[cap] = depth[cap]
        disk = measure(image, K, actual + [0.002, 0, 0], normal)
        np.testing.assert_allclose(disk["p_m"], actual, atol=0.0005)
        np.testing.assert_allclose(disk["normal"], normal, atol=0.0001)

    def test_foreground_occlusion_and_invalid_depth(self):
        image = frame()
        image.depth[288:345, 400:460] = 0.85
        features = detect(image)["disk_features"]
        self.assertIn("p_m", features["L"])
        self.assertNotIn("p_m", features["R"])
        image.depth[288:345, 180:240] = np.nan
        packet = detect(image)
        self.assertTrue(packet["valid"])
        self.assertNotIn("p_m", packet["disk_features"]["L"])

    def test_full_loss_is_reported(self):
        image = frame()
        image.rgb.fill(0)
        image.depth.fill(0)
        packet = detect(image)
        self.assertFalse(packet["valid"])
        self.assertFalse(packet["poses"])


class TestFusion(unittest.TestCase):
    def setUp(self):
        self.receiver = VisionReceiver(camera=(P_BC, R_BC))
        self.cov = self.receiver.default_cov
        self.packet = detect(frame())

    def test_single_update_and_covariance(self):
        raw = deepcopy(self.packet)
        result = fuse(self.packet, Phase.FAR, self.cov)
        self.assertEqual(self.packet, raw)
        self.assertEqual(len(result.weights), 2)
        self.assertAlmostEqual(result.span_m, 0.58, places=3)
        (item,) = result.packet["poses"]
        covariance = np.array(item["cov6"]).reshape(6, 6)
        np.testing.assert_allclose(covariance, covariance.T, atol=1e-15)
        self.assertGreater(np.linalg.eigvalsh(covariance)[0], 0)
        R = from_xyzw(item["q_xyzw"])
        centers = item["p_m"] + OFFSETS @ R.T
        self.assertAlmostEqual(np.linalg.norm(centers[1] - centers[0]), 0.58)
        self.receiver.remember(0.05, np.zeros(3), np.eye(3))
        self.assertTrue(self.receiver.ingest(result.packet, 0.10))
        self.assertFalse(self.receiver.ingest(result.packet, 0.10))
        self.assertEqual(self.receiver.predict(0.10).count, 1)

    def test_bad_span_rejects_pair(self):
        self.packet["disk_features"]["R"]["p_m"][0] += 0.005
        decision = fuse(self.packet, Phase.MID, self.cov)
        self.assertEqual(decision.rejected["R"], "inconsistent_pair")
        self.assertEqual(decision.weights, {})
        self.assertIs(decision.packet, self.packet)

    def test_missing_disk_and_low_quality_reduce_weight(self):
        a = fuse(self.packet, Phase.FAR, self.cov).weights["L"]
        b = fuse(self.packet, Phase.MID, self.cov).weights["L"]
        self.assertGreater(b, a)
        self.packet["disk_features"]["R"]["normal"] = [0, 0, -1]
        single = fuse(self.packet, Phase.MID, self.cov)
        self.assertEqual(list(single.weights), ["L"])
        self.assertLess(single.weights["L"], a)
        self.packet["disk_features"]["L"]["quality"] = 0.3
        weak = fuse(self.packet, Phase.MID, self.cov)
        self.assertLess(weak.weights["L"], single.weights["L"])

    def test_unusable_features_keep_panel(self):
        for value in (None, [1], [np.nan, 0, 1], [0, 0, 0], [0.29, 0.2, 1.1]):
            self.packet["disk_features"]["L"]["p_m"] = value
            self.packet["disk_features"]["R"] = {"reason": "occluded"}
            self.assertIs(fuse(self.packet, Phase.NEAR, self.cov).packet, self.packet)

    def test_v1_and_bad_body_still_use_receiver_validation(self):
        packet = deepcopy(self.packet)
        del packet["disk_features"]
        self.assertIs(fuse(packet, Phase.MID, self.cov).packet, packet)
        self.packet["poses"][0]["cov6"] = [-1] * 36
        result = fuse(self.packet, Phase.MID, self.cov)
        self.receiver.remember(0.05, np.zeros(3), np.eye(3))
        self.assertFalse(self.receiver.ingest(result.packet, 0.1))
        self.assertEqual(self.receiver.last_reason, "malformed")
