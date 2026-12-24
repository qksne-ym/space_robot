"""Separate RGB-D detector process using the existing ZeroMQ image interface."""

from contextlib import contextmanager
from multiprocessing import get_context

import zmq

from vision_grasp.perception.image_pose import estimate_pose
from vision_grasp.perception.image_stream import ImageSubscriber

from .detector import detect


def _serve(images, poses, panel_only, ready, stop):
    subscriber = ImageSubscriber(images)
    publisher = zmq.Context.instance().socket(zmq.PUB)
    process = estimate_pose if panel_only else detect
    try:
        publisher.setsockopt(zmq.SNDHWM, 4)
        publisher.bind(poses)
        ready.set()
        while not stop.is_set():
            frame = subscriber.latest(100)
            if frame is not None:
                publisher.send_json(process(frame), flags=zmq.DONTWAIT, allow_nan=False)
    finally:
        subscriber.close()
        publisher.close(linger=0)


@contextmanager
def publisher(images: str, poses: str, panel_only: bool):
    """Spawn before creating graphics contexts. Never leave a detector behind."""
    ctx = get_context("spawn")
    ready, stop = ctx.Event(), ctx.Event()
    proc = ctx.Process(target=_serve, args=(images, poses, panel_only, ready, stop))
    proc.start()
    try:
        if not ready.wait(5):
            raise RuntimeError("Vision publisher failed to start")
        yield
    finally:
        stop.set()
        proc.join(timeout=3)
        if proc.is_alive():
            proc.terminate()
            proc.join()
    if proc.exitcode:
        raise RuntimeError(f"Vision publisher exited with status {proc.exitcode}")
