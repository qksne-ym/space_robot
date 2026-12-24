"""Slower real dynamics tests, enabled explicitly with FULL_GRASP_TESTS=1."""
import os
import tempfile
from pathlib import Path
import unittest
import numpy as np
from vision_grasp.main import run,Config


@unittest.skipUnless(os.getenv('FULL_GRASP_TESTS')=='1','set FULL_GRASP_TESTS=1')
class ClosedLoop(unittest.TestCase):
    def test_delayed_disk_occlusion(self):
        result = run(Config(detail=False,hz=10.,delay=.15,frame='camera_optical',
                            kind='disk',occlusions=((13.,13.5),(21.,21.5))))
        self.assertIn('LOST',[e['stage'] for e in result['events']])
        self.assertTrue(result['success'],result)
        self.assertGreaterEqual(result['six_pad_s'],4.95)

    def test_full_image_and_replay(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)
            cfg=Config(mode='image',extended=True,out=str(path/'image'))
            result=run(cfg)
            self.assertTrue(result['success'],result)
            self.assertAlmostEqual(result['test_impulse_Ns'],.3,places=4)
            cfg.mode='replay'
            cfg.replay=str(path/'image/observations.jsonl')
            cfg.out=str(path/'replay')
            replay=run(cfg)
            self.assertTrue(replay['success'],replay)
            with np.load(path/'image/trajectory.npz') as a, np.load(path/'replay/trajectory.npz') as b:
                for k in a.files:
                    np.testing.assert_array_equal(a[k],b[k])
