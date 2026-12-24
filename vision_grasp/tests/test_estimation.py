"""Deterministic receiver experiments. Run from the project root."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import uuid

import numpy as np

from vision_grasp.estimation.predictor import exp, from_xyzw, left_jacobian, log, quat_xyzw
from vision_grasp.perception.mock_vision import MockVision
from vision_grasp.perception.vision_receiver import (
    OFFSETS, PoseRecorder, ReplaySource, VisionReceiver, ZmqSource,
)

P_BC = np.array([.92, 0, 0])
R_BC = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
CAM = P_BC, R_BC
V = np.array([0., .005, -.002])
W = np.array([.002, .008, .009])


def sample(t=0., kind='body'):
    source = MockVision(kind=kind, delay=0, pos_std=0, rot_std=0)
    source.capture(t, np.array([2.65, 0, 0])+V*t, exp(W*t))
    return source.poll(t)[0]


def experiment(kind='body', hz=20, delay=.05, seed=0, duration=20.):
    """Report position, orientation, velocity, spin and left disk error norms.

    First five values are filtered errors, sixth uses raw last-known position.
    Units are mm, mrad, mm/s, mrad/s, mm, mm. Discard a 2 s warm-up.
    """
    source = MockVision(kind=kind, frame='camera_optical', camera=CAM, hz=hz,
                        delay=delay, seed=seed)
    receiver = VisionReceiver(camera=CAM)
    errors = []
    measured = None
    for i in range(round(duration/.005)+1):
        t = i*.005
        p, R = np.array([2.65, 0., 0.])+V*t, exp(W*t)
        b = np.array([.001, -.002, .003])*t
        B = exp(np.array([0., -.002, .003])*t)
        source.capture(t, p, R, b, B)
        receiver.remember(t, b, B)
        for msg in source.poll(t):
            if receiver.ingest(msg, t):
                measured = receiver.filter.obs[-1]
        e = receiver.predict(t)
        if t > 2. and e is not None:
            dp = e.p-p
            errors.append([np.linalg.norm(dp), np.linalg.norm(log(e.R @ R.T)),
                           np.linalg.norm(e.v-V), np.linalg.norm(e.omega-W),
                           np.linalg.norm(dp+(e.R-R) @ OFFSETS[0]),
                           np.linalg.norm(measured.p-p)])
    values = np.array(errors)*1000
    return receiver.stats, values.mean(axis=0), values.max(axis=0)


class EstimationTests(unittest.TestCase):
    def test_direction_conventions(self):
        for w in (np.zeros(3), np.array([.7, .2, -.4]), np.array([0., 0., np.pi])):
            R = exp(w)
            np.testing.assert_allclose(exp(log(R)), R, atol=1.e-12)
            np.testing.assert_allclose(from_xyzw(-quat_xyzw(R)), R, atol=1.e-12)
            # Verify the left-error Jacobian against a finite difference.
            dv = np.array([.1, -.7, .2])
            d = log(exp(w+1.e-7*dv) @ R.T)/1.e-7
            np.testing.assert_allclose(d, left_jacobian(w) @ dv, atol=2.e-8)

    def test_protocol_examples(self):
        file = Path(__file__).resolve().parents[2]/'vision_grasp_plan/pose_examples.jsonl'
        rec = VisionReceiver()
        packets = ReplaySource(file).poll(3.)
        for msg in packets:
            t = msg['capture_ns']*1e-9
            rec.remember(t, np.zeros(3), np.eye(3))
            self.assertEqual(rec.ingest(msg, t), msg['valid'])
        x = rec.predict(2.1)
        np.testing.assert_allclose(x.p, [2.65, 0., 0.], atol=1.e-12)
        self.assertEqual((x.count, x.streak), (2, 0))
        self.assertAlmostEqual(x.age, .05)

    def test_camera_interpolated_at_capture(self):
        rec = VisionReceiver()
        target = np.array([2.7, .05, .03])
        Rt = exp(np.array([.05, .02, .01]))
        sensor = MockVision(frame='camera_optical', pos_std=0., rot_std=0., delay=.05)

        def poses(t):
            b, B = np.array([t, 0., 0.]), exp(np.array([0., 0., t]))
            return b, B, (P_BC+np.array([0., t, 0.]), exp(np.array([t, 0., 0.])) @ R_BC)
        rec.remember(.0, *poses(0.))
        rec.remember(.1, *poses(.1))
        sensor.capture(.05, target, Rt, *poses(.05))
        self.assertTrue(rec.ingest(sensor.poll(.1)[0], .1))
        e = rec.predict(.1)
        np.testing.assert_allclose(e.p, target, atol=1.e-12)
        np.testing.assert_allclose(e.R, Rt, atol=1.e-12)

    def test_disk_tcp_no_double_correction(self):
        for kind in ['disk', 'tcp']:
            msg = sample(.2, kind)
            for pose in msg['poses']:
                pose['roll_observed'] = False
            rec = VisionReceiver()
            self.assertTrue(rec.ingest(msg, .2))
            e = rec.predict(.2)
            np.testing.assert_allclose(e.p, [2.65, .001, -.0004], atol=1.e-12)
            np.testing.assert_allclose(e.R, exp(W*.2), atol=1.e-12)
            msg['poses'].pop()
            rec = VisionReceiver()
            self.assertFalse(rec.ingest(msg, .2))
            self.assertEqual(rec.last_reason, 'unobservable')
            msg['poses'][0]['roll_observed'] = True
            self.assertTrue(VisionReceiver().ingest(msg, .2))
        msg = sample(0, 'disk')
        msg['poses'][1]['p_m'][1] += .1
        rec = VisionReceiver()
        self.assertFalse(rec.ingest(msg, .1))
        self.assertEqual(rec.last_reason, 'inconsistent_pair')

    def test_delayed_replay_matches_chronological_filter(self):
        source = MockVision(delay=0.)
        records = []
        for i in range(40):
            t = i*.05
            source.capture(t, np.array([2.65, 0, 0])+V*t, exp(W*t))
            records.extend(source.poll(t))
        ordered, delayed = VisionReceiver(), VisionReceiver()
        for i, msg in enumerate(records):
            self.assertTrue(ordered.ingest(msg, i*.05))
        for k in range(0, len(records), 4):
            for msg in records[k:k+4][::-1]:
                self.assertTrue(delayed.ingest(msg, (k+3)*.05))
        e1, e2 = ordered.predict(2.05), delayed.predict(2.05)
        for name in ('p', 'v', 'R', 'omega', 'cov'):
            np.testing.assert_allclose(getattr(e1, name), getattr(e2, name), atol=1.e-12)
        self.assertGreater(np.linalg.eigvalsh(e2.cov).min(), 0.)
        self.assertLessEqual(len(delayed.filter.times), 22)

    def test_drop_duplicate_and_outlier(self):
        rec = VisionReceiver()
        self.assertIsNone(rec.predict(0.))
        params = [('future', dict(capture_ns=1010000000)),
                  ('stale', dict(capture_ns=0)), ('foreign', dict(target_id='other')),
                  ('foreign', dict(episode='other')), ('clock', dict(clock='unix')),
                  ('malformed', dict(seq=None)), ('malformed', dict(valid=1)),
                  ('malformed', dict(poses=[{}])), ('invalid', dict(valid=False)),
                  ('confidence', dict(confidence=.01))]
        for i, (reason, kwargs) in enumerate(params):
            m = sample(.8)
            m['seq'] = i
            m.update(kwargs)
            self.assertFalse(rec.ingest(m, 1.005))
            self.assertEqual(rec.last_reason, reason)
        a = sample(1.1)
        a['seq'] = 100
        self.assertTrue(rec.ingest(a, 1.1))
        self.assertFalse(rec.ingest(a, 1.1))
        self.assertEqual(rec.last_reason, 'duplicate')
        b = sample(1.15)
        b['seq'] = 101
        b['poses'][0]['p_m'][0] += .2
        self.assertFalse(rec.ingest(b, 1.2))
        self.assertEqual(rec.last_reason, 'outlier')
        self.assertAlmostEqual(rec.predict(1.2).age, .1)
        self.assertEqual(rec.predict(1.2).streak, 0)

    def test_uncertainty_growth_and_recovery(self):
        source = MockVision(occlusions=[(.5, 1.4)], delay=.05)
        rec = VisionReceiver()
        result = {}
        for i in range(41):
            t = i*.05
            source.capture(t, np.array([2.65, 0., 0.]), np.eye(3))
            for m in source.poll(t):
                rec.ingest(m, t)
            result[i] = rec.predict(t)
        self.assertGreater(result[28].age, .85)
        self.assertGreater(result[28].sigma_p, result[10].sigma_p)
        self.assertEqual(result[28].streak, 0)
        self.assertEqual(result[29].streak, 1)
        self.assertGreaterEqual(result[40].streak, 5)
        self.assertLess(result[40].sigma_p, result[28].sigma_p)

    def test_covariance_and_invalid_quaternions(self):
        msg = sample()
        for q in [[0, 0, 0, 0], [1, 2], [1, 2, 3, 4], [0, 0, np.nan, 0]]:
            bad = deepcopy(msg)
            bad['poses'][0]['q_xyzw'] = q
            self.assertFalse(VisionReceiver().ingest(bad, 0.))
        msg['poses'][0]['cov6'] = (-np.eye(6)).ravel().tolist()
        self.assertFalse(VisionReceiver().ingest(msg, 0.))
        msg['poses'][0]['cov6'] = (np.eye(6)*1.e-6).ravel().tolist()
        rec = VisionReceiver()
        self.assertTrue(rec.ingest(msg, 0.))
        self.assertAlmostEqual(rec.predict(0.).sigma_p, .001, places=6)

    def test_mock_rate_loss_and_recorded_time(self):
        sensor = MockVision(hz=30, delay=.05, jitter=.04, drop=.2, seed=3)
        p = np.array([2.65, 0., 0.])
        with tempfile.TemporaryDirectory() as td:
            recorder = PoseRecorder(Path(td)/'packets.jsonl')
            events = []
            for i in range(400):
                t = i*.005
                sensor.capture(t, p, np.eye(3))
                for msg in sensor.poll(t):
                    recorder.write(msg, t)
                    events.append((t, msg['seq']))
            recorder.close()
            self.assertEqual(sensor.seq, 60)
            self.assertTrue(20 < len(events) < 60)
            self.assertNotEqual([s for _, s in events], sorted(s for _, s in events))
            replay = ReplaySource(Path(td)/'packets.jsonl')
            self.assertEqual(events, [(i*.005, m['seq']) for i in range(400)
                                       for m in replay.poll(i*.005)])

    def test_zmq_live_nonblocking(self):
        import zmq
        endpoint = 'inproc://pose-tests-'+uuid.uuid4().hex
        pub = zmq.Context.instance().socket(zmq.XPUB)
        pub.bind(endpoint)
        sub = ZmqSource(endpoint)
        try:
            self.assertEqual(sub.poll(0.), [])
            self.assertTrue(pub.poll(timeout=1500))
            self.assertEqual(pub.recv(), b'\x01')
            pub.send(b'{not json}')
            pub.send_json(sample())
            self.assertTrue(sub.sock.poll(timeout=1500))
            messages = sub.poll(.1)
            if not messages:
                self.assertTrue(sub.sock.poll(timeout=1500))
                messages = sub.poll(.1)
            self.assertEqual(sub.malformed, 1)
            self.assertEqual(len(messages), 1)
            self.assertTrue(VisionReceiver().ingest(messages[0], .1))
        finally:
            sub.close()
            pub.close(linger=0)

    def test_delayed_moving_body_accuracy(self):
        for kind in ('body', 'disk', 'tcp'):
            stats, mean, peak = experiment(kind, duration=5.)
            self.assertEqual(stats['accepted'], 100)
            self.assertLess(mean[4], .5)
            self.assertLess(peak[4], 1.5)
            self.assertLess(mean[2], .8)
            self.assertLess(mean[0], mean[5])


if __name__ == '__main__':
    unittest.main()
