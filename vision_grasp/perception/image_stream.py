"""RGB-D transport and independent example vision process. No simulator state."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import zmq

from vision_grasp.perception.image_pose import estimate_pose
from vision_grasp.sim.camera import Frame, WIDTH, HEIGHT

IMAGE_ENDPOINT = 'tcp://127.0.0.1:5560'
POSE_ENDPOINT = 'tcp://127.0.0.1:5559'


def decode(parts):
    """Decode one complete frame and reject malformed metadata or pixel buffers."""
    header, rgb, depth = parts
    meta = json.loads(header)
    if not isinstance(meta, dict) or len(header) > 4096:
        raise ValueError('invalid metadata')
    if not (meta.get('v') == 1 and meta.get('frame') == 'camera_optical' and
            meta.get('clock') == 'sim' and type(meta.get('episode')) is str and
            type(meta.get('seq')) is int and type(meta.get('capture_ns')) is int and
            meta.get('color') == 'rgb8' and meta.get('depth') == 'f32le_z_m' and
            meta.get('width') == WIDTH and meta.get('height') == HEIGHT):
        raise ValueError('unsupported image format')
    K = np.asarray(meta.get('K'), dtype=float)
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0,0], K[1,1]) <= 0:
        raise ValueError('invalid intrinsic matrix')
    return Frame(meta, np.frombuffer(rgb, np.uint8).reshape(HEIGHT, WIDTH, 3),
                 np.frombuffer(depth, '<f4').reshape(HEIGHT, WIDTH))


class ImagePublisher:
    """One ZeroMQ multipart message: UTF-8 header, RGB bytes, metric depth bytes."""
    def __init__(self, endpoint=IMAGE_ENDPOINT):
        self.socket = zmq.Context.instance().socket(zmq.PUB)
        self.socket.setsockopt(zmq.SNDHWM, 2)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.bind(endpoint)

    def send(self, frame):
        payload = [json.dumps(frame.meta, allow_nan=False).encode(), frame.rgb, frame.depth]
        self.socket.send_multipart(payload, flags=zmq.DONTWAIT, copy=False)

    def close(self):
        self.socket.close(linger=0)


class ImageSubscriber:
    def __init__(self, endpoint=IMAGE_ENDPOINT):
        self.socket = zmq.Context.instance().socket(zmq.SUB)
        self.socket.setsockopt(zmq.SUBSCRIBE, b'')
        self.socket.setsockopt(zmq.RCVHWM, 2)
        self.socket.setsockopt(zmq.MAXMSGSIZE, WIDTH*HEIGHT*4)
        self.socket.connect(endpoint)
        self.malformed = 0

    def latest(self, timeout_ms):
        if not self.socket.poll(timeout_ms):
            return None
        frame = None
        # Bounded drain. Do not use CONFLATE with multipart image messages.
        for _ in range(2):
            try:
                raw = self.socket.recv_multipart(zmq.DONTWAIT)
                frame = decode(raw)
            except zmq.Again:
                break
            except (ValueError, TypeError, UnicodeError, RecursionError, OverflowError):
                self.malformed += 1
        return frame

    def close(self):
        self.socket.close(linger=0)


def run(images=IMAGE_ENDPOINT, poses=POSE_ENDPOINT, max_frames=0, idle_s=0.,
        record=None, snapshot=None):
    """Receive images, estimate a 6D pose, publish one JSON message per frame."""
    inp = ImageSubscriber(images)
    out = zmq.Context.instance().socket(zmq.PUB)
    out.setsockopt(zmq.SNDHWM, 4)
    out.bind(poses)
    log = None
    if record:
        Path(record).parent.mkdir(parents=True, exist_ok=True)
        log = Path(record).open('w', encoding='utf-8')
    print(f'RGB-D SUB {images} -> poses PUB {poses}', flush=True)
    count = valid = 0
    last = time.monotonic()
    try:
        while not max_frames or count < max_frames:
            frame = inp.latest(100)
            if frame is None:
                if idle_s and time.monotonic()-last > idle_s:
                    break
                continue
            last = time.monotonic()
            msg = estimate_pose(frame)
            out.send_json(msg, flags=zmq.DONTWAIT)
            if log:
                log.write(json.dumps(msg, allow_nan=False)+'\n')
            if not count and snapshot:
                Path(snapshot).parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(snapshot, meta=json.dumps(frame.meta),
                                    rgb=frame.rgb, depth=frame.depth)
            count += 1
            valid += int(msg['valid'])
            if count % 100 == 0:
                print(f'{valid}/{count} valid, latest frame {msg["seq"]}', flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        inp.close()
        out.close(linger=0)
        if log:
            log.close()
    summary = dict(images=count, valid=valid, malformed=inp.malformed)
    print(json.dumps(summary), flush=True)
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--images', default=IMAGE_ENDPOINT)
    cli.add_argument('--poses', default=POSE_ENDPOINT)
    cli.add_argument('--max-frames', type=int, default=0)
    cli.add_argument('--idle-s', type=float, default=0.)
    cli.add_argument('--record', help='Optional raw outgoing pose JSONL path')
    cli.add_argument('--snapshot', help='Optional first RGB-D frame .npz path')
    run(**vars(cli.parse_args()))


if __name__ == '__main__':
    main()
