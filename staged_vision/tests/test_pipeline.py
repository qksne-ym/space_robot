"""Phase decisions, timing, image-only closed loop and deterministic replay."""

import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from staged_vision.benchmark import scenario
from staged_vision.phases import Phase, choose, geometry
from staged_vision.run import run
from staged_vision.stream import StagedStream
from vision_grasp.perception.vision_receiver import OFFSETS


class TestPhases(unittest.TestCase):
    def test_use_both_tcp_distances_and_signed_projection(self):
        tcp = OFFSETS - np.array([[0.148, 0.227, 0], [0.1, 0, 0]])
        relative = geometry(tcp, np.zeros(3), np.eye(3))
        np.testing.assert_allclose(relative.axial, [0.148, 0.1])
        np.testing.assert_allclose(relative.lateral, [0.227, 0], atol=1e-12)
        self.assertEqual(choose("TURN", relative, True), Phase.MID)
        tcp[1, 0] -= 0.21
        relative = geometry(tcp, np.zeros(3), np.eye(3))
        self.assertEqual(choose("TURN", relative, True), Phase.FAR)
        tcp[0, 0] += 0.15
        self.assertLess(geometry(tcp, np.zeros(3), np.eye(3)).axial[0], 0)

    def test_sync_close_and_loss(self):
        relative = geometry(OFFSETS - [0.099, 0, 0], np.zeros(3), np.eye(3))
        self.assertEqual(choose("SYNC", relative, True), Phase.MID)
        self.assertEqual(choose("APPROACH", relative, True), Phase.NEAR)
        self.assertEqual(choose("APPROACH", relative, False), Phase.WAIT)
        self.assertEqual(choose("LOST", relative, True), Phase.WAIT)
        self.assertEqual(choose("HOLD", relative, False), Phase.CONTACT)
        self.assertEqual(choose("SEARCH", None, False), Phase.WAIT)

    def test_phase_is_recovered_at_exposure(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "empty.jsonl"
            path.touch()
            cfg = replace(scenario("combined"), mode="replay", replay=str(path), detail=False)
            stream = StagedStream(cfg, None)
            self.addCleanup(stream.close)
            stream.phases.extend([(5, Phase.FAR), (10, Phase.MID), (18, Phase.NEAR)])
            for t, expected in [
                (0, Phase.WAIT),
                (8, Phase.FAR),
                (18, Phase.NEAR),
                (10, Phase.MID),
                (None, Phase.WAIT),
            ]:
                self.assertEqual(stream.at_capture(t), expected)


@unittest.skipUnless(os.getenv("FULL_GRASP_TESTS") == "1", "set FULL_GRASP_TESTS=1")
class TestImageLoop(unittest.TestCase):
    def test_image_and_replay(self):
        with TemporaryDirectory() as root:
            src, dst = Path(root) / "src", Path(root) / "dst"
            cfg = replace(scenario("combined"), out=str(src))
            result = run(cfg)
            self.assertTrue(result["success"], result["failure"])
            self.assertFalse(result["early_contact"])
            self.assertGreaterEqual(result["six_pad_s"], 4.95)
            self.assertEqual(
                [e["phase"] for e in result["visual_phases"]],
                ["WAIT", "FAR", "MID", "NEAR", "CONTACT"],
            )
            self.assertGreater(result["observations_by_phase"]["FAR"]["pair"], 0)
            self.assertGreater(result["observations_by_phase"]["NEAR"]["body"], 0)
            replay = run(
                replace(cfg, mode="replay", out=str(dst), replay=str(src / "observations.jsonl"))
            )
            self.assertTrue(replay["success"], replay["failure"])
            self.assertEqual(result["observations_by_phase"], replay["observations_by_phase"])
            with np.load(src / "trajectory.npz") as a, np.load(dst / "trajectory.npz") as b:
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])

    def test_blind_prevents_planning(self):
        result = run(replace(scenario("blind"), detail=False))
        self.assertFalse(result["success"])
        self.assertIsNone(result["first_contact_s"])
        self.assertEqual(result["attempts"], 0)
        self.assertEqual(result["events"][-1]["stage"], "ABORT")
