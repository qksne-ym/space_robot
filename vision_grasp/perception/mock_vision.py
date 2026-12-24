"""Synthetic asynchronous sensor for the same v1 wire interface as live vision."""
import heapq

import numpy as np

from vision_grasp.estimation.predictor import exp, quat_xyzw
from .vision_receiver import OFFSETS, R_TD, TCP_DEPTH


class MockVision:
    """Only this sensor and the independent evaluator may see target truth.

    Every sampled message contains observed poses only. Delayed delivery is
    scheduled with a heap to allow out-of-order packets when jitter is large.
    """

    def __init__(self, hz=20, delay=.05, pos_std=.0003, rot_std=np.deg2rad(.03),
                 seed=0, drop=0., occlusions=(), jitter=0., kind='body',
                 frame='world', camera=None, episode='sim01', target_id='sat1',
                 tcp_depth=TCP_DEPTH):
        if (not 0 < hz <= 200 or not 0 <= drop <= 1 or
                min(delay, pos_std, rot_std, jitter) < 0 or
                not np.all(np.isfinite([delay, jitter, pos_std, rot_std]))):
            raise ValueError('invalid camera rate, delay, noise or loss probability')
        if frame not in ('base', 'world', 'camera_optical') or kind not in ('body', 'disk', 'tcp'):
            raise ValueError('unknown pose frame or measurement type')
        self.hz, self.delay, self.jitter, self.drop = hz, delay, jitter, drop
        self.pos_std, self.rot_std = pos_std, rot_std
        self.episode, self.target_id, self.depth = episode, target_id, tcp_depth
        self.frame, self.kind, self.camera = frame, kind, camera
        self.rng = np.random.default_rng(seed)
        self.occlusions = tuple(occlusions)
        self.pending = []
        self.next_tick = None
        self.seq = 0

    def _measure(self, label, p, R):
        measured_p = p + self.rng.normal(0., self.pos_std, 3)
        measured_R = exp(self.rng.normal(0., self.rot_std, 3)) @ R
        return dict(child=label, p_m=measured_p.tolist(),
                    q_xyzw=quat_xyzw(measured_R).tolist())

    def capture(self, t, target_p, target_R, base_p=None, base_R=None, camera=None):
        if self.next_tick is None:
            self.next_tick = t
        if t+1e-9 < self.next_tick:
            return
        # The recorded timestamp is the actual sampled tick. Do not attach
        # a scheduled time to a newer state when frame rate does not divide 200.
        self.next_tick += max(1, int((t+1e-9-self.next_tick)*self.hz)+1)/self.hz
        self.seq += 1
        if self.rng.random() < self.drop:
            return
        valid = not any(start <= t < end for start, end in self.occlusions)
        poses = []
        if valid:
            p, R = np.asarray(target_p), np.asarray(target_R)
            if self.frame != 'world':
                p = base_R.T @ (p-base_p)
                R = base_R.T @ R
                if self.frame == 'camera_optical':
                    p_bc, R_bc = self.camera if camera is None else camera
                    p = R_bc.T @ (p-p_bc)
                    R = R_bc.T @ R
            if self.kind == 'body':
                poses.append(self._measure('target_body', p, R))
            else:
                for arm, side in enumerate(('L', 'R')):
                    c = p + R @ OFFSETS[arm]
                    if self.kind == 'tcp':
                        c = c-self.depth*R[:, 0]
                    poses.append(self._measure(self.kind+'_'+side, c, R @ R_TD))
        msg = dict(v=1, episode=self.episode, seq=self.seq, capture_ns=round(t*1e9),
                   clock='sim', target_id=self.target_id, valid=valid, frame=self.frame,
                   confidence=1. if valid else 0., poses=poses)
        latency = max(0., self.delay + self.rng.normal(0., self.jitter))
        heapq.heappush(self.pending, (t+latency, self.seq, msg))

    def poll(self, t):
        frames = []
        while self.pending and self.pending[0][0] <= t+1e-9:
            frames.append(heapq.heappop(self.pending)[2])
        return frames

    def close(self):
        self.pending.clear()
