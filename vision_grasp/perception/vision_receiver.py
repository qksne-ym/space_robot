"""Pose protocol v1, exposure-time transforms and nonblocking pose sources.

There is no simulation data handle here. Only the servicer's proprioception
and the packets from a measured, simulated or replayed camera are accepted.
"""
from bisect import bisect_left
from collections import Counter, deque
import json
from pathlib import Path

import numpy as np

from vision_grasp.estimation.predictor import exp, from_xyzw, log, skew
from vision_grasp.estimation.target_filter import Observation, TargetFilter

OFFSETS = np.array([[-.63, .29, -.2], [-.63, -.29, -.2]])
R_TD = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
TCP_DEPTH = .02755
IDENTITY = (np.zeros(3), np.eye(3))


def _copy_pose(pose):
    if pose is None:
        return None
    return tuple(np.array(a, dtype=float, copy=True) for a in pose)


def _lerp(a, b, s):
    if a is None or b is None:
        return None
    return a[0]+s*(b[0]-a[0]), exp(s*log(b[1] @ a[1].T)) @ a[1]


class _History:
    def __init__(self, lag):
        self.lag = lag
        self.frames = deque()

    def append(self, t, base, camera):
        if self.frames and t < self.frames[-1][0]:
            raise ValueError('Time went backwards, reset the receiver for each episode')
        if self.frames and t == self.frames[-1][0]:
            self.frames.pop()
        self.frames.append((t, _copy_pose(base), _copy_pose(camera)))
        while len(self.frames) > 2 and self.frames[1][0] < t-self.lag:
            self.frames.popleft()

    def transform(self, t, frame):
        if frame == 'world':
            return IDENTITY
        frames = self.frames
        if not frames or t < frames[0][0]-1e-9 or t > frames[-1][0]+1e-9:
            raise LookupError('missing_pose')
        k = min(len(frames)-1, bisect_left(frames, t, key=lambda r: r[0]))
        right = frames[k]
        if k == 0 or abs(right[0]-t) < 1e-9:
            base, camera = right[1:]
        else:
            left = frames[k-1]
            ratio = (t-left[0])/(right[0]-left[0])
            base = _lerp(left[1], right[1], ratio)
            camera = _lerp(left[2], right[2], ratio)
        if frame == 'base':
            return base
        if frame != 'camera_optical' or camera is None:
            raise LookupError('missing_camera')
        return base[0]+base[1] @ camera[0], base[1] @ camera[1]


def _measurement_cov(item, default, R):
    if 'cov6' not in item:
        return default
    cov = np.asarray(item['cov6'], dtype=float).reshape(6, 6)
    if (not np.isfinite(cov).all() or not np.allclose(cov, cov.T, atol=1e-12)
            or np.linalg.eigvalsh(cov)[0] < -1e-12):
        raise ValueError('invalid measurement covariance')
    B = np.zeros((6, 6))
    B[:3, :3] = B[3:, 3:] = R
    return B @ ((cov+cov.T)*.5) @ B.T + np.eye(6)*1e-10


def _normalize(v):
    n = np.linalg.norm(v)
    if not n > 1e-6:
        raise ValueError('degenerate disk geometry')
    return v/n


def _reconstruct(items, p_ref, R_ref, default_cov, depth):
    """Return target body pose and approximate covariance in world axes."""
    if not isinstance(items, list) or not 1 <= len(items) <= 2:
        raise ValueError('expected a body, disk(s) or TCP(s)')
    points = {}
    kind = None
    for item in items:
        name = item['child']
        p = np.asarray(item['p_m'], dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all() or np.max(np.abs(p)) > 100.:
            raise ValueError('invalid position')
        pos = p_ref + R_ref @ p
        R = R_ref @ from_xyzw(item['q_xyzw'])
        cov = _measurement_cov(item, default_cov, R_ref)
        if name == 'target_body' and len(items) == 1:
            return pos, R, cov
        if name not in ('disk_L', 'disk_R', 'tcp_L', 'tcp_R'):
            raise ValueError('unknown pose or mixed semantics')
        prefix, side = name.split('_')
        if side in points or kind not in (None, prefix):
            raise ValueError('duplicate or mixed measurement type')
        kind = prefix
        arm = 0 if side == 'L' else 1
        offset = OFFSETS[arm].copy()
        if kind == 'tcp':
            offset[0] -= depth
        roll = item.get('roll_observed', kind == 'disk' or len(items) == 1)
        if type(roll) is not bool:
            raise ValueError('invalid roll flag')
        points[side] = (pos, R @ R_TD.T, offset, roll, cov)
    values = list(points.values())
    cov = sum(v[4] for v in values)/len(values)
    if len(values) == 1:
        pos, R, r, roll, _ = values[0]
        if not roll:
            raise LookupError('unobservable')
    else:
        left, right = points['L'], points['R']
        a, b = left[1], right[1]
        baseline = left[0]-right[0]
        axis = _normalize(a[:, 0]+b[:, 0])
        if (abs(np.linalg.norm(baseline)-.58) > .04 or
                abs(baseline @ axis) > .06 or a[:, 0] @ b[:, 0] < .97):
            raise LookupError('inconsistent_pair')
        # Two centers and an approach direction determine the orientation
        # even if roll around each circular disk's normal is unobservable.
        z = _normalize(np.cross(axis, baseline))
        geom = np.column_stack([axis, np.cross(z, axis), z])
        observed = [v[1] for v in values if v[3]]
        if any(np.linalg.norm(log(M @ geom.T)) > .20 for M in observed):
            raise LookupError('inconsistent_pair')
        if len(observed) == 2:
            R = exp(.5*log(b @ a.T)) @ a
        elif observed:
            R = observed[0]
        else:
            R = geom
            # Two independent center measurements contribute roll noise.
            roll_var = 2.*np.linalg.eigvalsh(cov[:3, :3])[-1]/.58**2
            cov[3:, 3:] += np.outer(axis, axis)*roll_var
        r = .5*(left[2]+right[2])
        pos = .5*(left[0]+right[0])
    # p_T = p_i - R r_i. Preserve the induced position/angle correlation.
    B = np.eye(6)
    B[:3, 3:] = skew(R @ r)
    return pos-R @ r, R, B @ cov @ B.T


class VisionReceiver:
    """Single owner of the ESKF. Call remember before poll/ingest each tick."""

    def __init__(self, pos_std=.0003, rot_std=np.deg2rad(.03),
                 episode='sim01', target_id='sat1', camera=None,
                 min_confidence=.3, lag=1., tcp_depth=TCP_DEPTH, **filter_options):
        if not (0 < lag <= 30 and 0 <= pos_std < 1 and 0 <= rot_std < 3.15
                and 0 <= min_confidence <= 1 and 0 <= tcp_depth < .25):
            raise ValueError('invalid vision options')
        self.episode, self.target_id = episode, target_id
        self.camera = _copy_pose(camera)
        self.min_confidence = min_confidence
        self.lag, self.depth = lag, tcp_depth
        self.default_cov = np.diag([max(pos_std, 3e-5)**2]*3 + [max(rot_std, 5e-5)**2]*3)
        self.history = _History(lag)
        self.filter = TargetFilter(lag=lag, **filter_options)
        self.stats = Counter()
        self.seen = {}
        self.last_reason = None

    def remember(self, t, base_p, base_R, camera=None):
        self.history.append(t, (base_p, base_R), self.camera if camera is None else camera)

    def _decode(self, msg, now):
        if not isinstance(msg, dict) or msg.get('v') != 1:
            return 'protocol'
        if msg['episode'] != self.episode or msg['target_id'] != self.target_id:
            return 'foreign'
        if msg['clock'] != 'sim':
            return 'clock'
        if msg['frame'] not in ('world', 'base', 'camera_optical'):
            return 'frame'
        seq, ns = msg['seq'], msg['capture_ns']
        if type(seq) is not int or type(ns) is not int or min(seq, ns) < 0:
            return 'malformed'
        t = ns*1e-9
        if t > now+1e-9:
            return 'future'
        if t < now-self.lag-1e-9:
            return 'stale'
        if seq in self.seen:
            return 'duplicate'
        # Permit reordering. Bound memory even with a corrupt publisher.
        if len(self.seen) >= 512:
            self.seen = {s: u for s, u in self.seen.items() if u >= now-self.lag}
            if len(self.seen) >= 512:
                return 'overflow'
        self.seen[seq] = t
        confidence = float(msg.get('confidence', 1.))
        if not 0. <= confidence <= 1. or type(msg['valid']) is not bool:
            return 'malformed'
        if not msg['valid'] or confidence < self.min_confidence:
            self.filter.lost(t)
            return 'invalid' if not msg['valid'] else 'confidence'
        p_ref, R_ref = self.history.transform(t, msg['frame'])
        p, R, cov = _reconstruct(msg['poses'], p_ref, R_ref, self.default_cov, self.depth)
        return self.filter.observe(Observation(t, p, R, cov))

    def ingest(self, msg, now):
        """Validate, transform and correct. Bad packets never block the servo."""
        self.stats['received'] += 1
        try:
            code = self._decode(msg, now)
        except (KeyError, IndexError, TypeError, ValueError, OverflowError,
                FloatingPointError, np.linalg.LinAlgError):
            code = 'malformed'
        except LookupError as err:
            code = str(err)
        self.last_reason = code
        self.stats[code] += 1
        if code != 'accepted':
            self.stats['rejected'] += 1
        return code == 'accepted'

    def predict(self, t):
        return self.filter.predict(t)


class PoseRecorder:
    """JSONL records include receipt time so a replay preserves latency."""

    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open('w', encoding='utf-8')

    def write(self, msg, t):
        self.file.write(json.dumps(dict(msg, arrival_ns=round(t*1e9)),
                                   ensure_ascii=False, allow_nan=False)+'\n')

    def close(self):
        self.file.close()


class ReplaySource:
    def __init__(self, path):
        with Path(path).open(encoding='utf-8') as f:
            records = [json.loads(line) for line in f if line.strip()]
        self.frames = deque(sorted(records, key=lambda m: m.get('arrival_ns', m['capture_ns'])))

    def poll(self, t):
        out = []
        ns = round(t*1e9)
        while self.frames:
            msg = self.frames[0]
            if msg.get('arrival_ns', msg['capture_ns']) > ns:
                break
            out.append(self.frames.popleft())
        return out

    def close(self):
        self.frames.clear()


class ZmqSource:
    """One UTF-8 JSON object per PUB message, nonblocking bounded SUB drain."""

    def __init__(self, endpoint, bind=False, capacity=16):
        import zmq
        self.zmq = zmq
        self.sock = zmq.Context.instance().socket(zmq.SUB)
        self.sock.setsockopt(zmq.SUBSCRIBE, b'')
        self.sock.setsockopt(zmq.RCVHWM, capacity)
        self.sock.setsockopt(zmq.MAXMSGSIZE, 16384)
        self.sock.setsockopt(zmq.LINGER, 0)
        (self.sock.bind if bind else self.sock.connect)(endpoint)
        self.capacity = capacity
        self.malformed = 0

    def poll(self, t):
        out = []
        for _ in range(self.capacity):
            try:
                payload = self.sock.recv(self.zmq.DONTWAIT)
            except self.zmq.Again:
                break
            try:
                item = json.loads(payload)
                if not isinstance(item, dict):
                    raise ValueError
                out.append(item)
            except (UnicodeError, ValueError, RecursionError):
                self.malformed += 1
        return out

    def close(self):
        self.sock.close(linger=0)
