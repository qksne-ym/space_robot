"""Acquisition adapters. Raw plant data stops here."""
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from queue import Queue, Empty, Full
from threading import Thread,Event
from time import perf_counter
import numpy as np
import mujoco as mj
from vision_grasp.sim.camera import RGBDCamera, P_BC, R_BC
from vision_grasp.perception.vision_receiver import VisionReceiver, PoseRecorder, ReplaySource, ZmqSource
from vision_grasp.perception.mock_vision import MockVision
from vision_grasp.evaluation.metrics import distribution


class ImageWorker:
    """Publish from a separate GL context; do not block control on rendering."""
    def __init__(self,m,endpoint,episode):
        self.incoming = Queue(maxsize=1)
        self.ready = Event()
        self.error = None
        self.sent = self.dropped = 0
        self.worker = Thread(target=self._loop,args=(m,endpoint,episode),daemon=True)
        self.worker.start()
        if not self.ready.wait(15):
            raise RuntimeError('Renderer initialization timed out')
        self.check()

    def _loop(self,m,endpoint,episode):
        try:
            from vision_grasp.perception.image_stream import ImagePublisher
            d = mj.MjData(m)
            with ExitStack() as stack:
                cam = RGBDCamera(m)
                stack.callback(cam.close)
                pub = ImagePublisher(endpoint)
                stack.callback(pub.close)
                self.ready.set()
                while True:
                    item = self.incoming.get()
                    if item is None:
                        break
                    d.time,seq,d.qpos[:] = item
                    mj.mj_forward(m,d)
                    pub.send(cam.capture(d,seq,episode=episode))
                    self.sent += 1
        except Exception as e:
            self.error = e
            self.ready.set()

    def check(self):
        if self.error:
            raise RuntimeError('Image publisher stopped') from self.error

    def submit(self,d,seq):
        self.check()
        try:
            self.incoming.put_nowait((d.time,seq,d.qpos.copy()))
        except Full:
            self.dropped += 1

    def close(self):
        self.check()
        self.incoming.put(None,timeout=5.)
        self.worker.join(timeout=10)
        self.check()


class Stream:
    def __init__(self,cfg,model):
        self.cfg = cfg
        self.mode = cfg.mode
        self.out = ExitStack()
        extrinsic = P_BC,R_BC
        if cfg.calibration:
            import json
            cal = json.loads(Path(cfg.calibration).read_text())
            p,R = np.asarray(cal['p_BC_m']),np.asarray(cal['R_BC'])
            if p.shape!=(3,) or R.shape!=(3,3) or not np.allclose(R.T@R,np.eye(3)) or np.linalg.det(R)<0:
                raise ValueError('Expected proper camera extrinsics')
            extrinsic = p,R
        options = dict(pos_std=cfg.pos_std,rot_std=cfg.rot_std,episode=cfg.episode,
                       camera=extrinsic,tcp_depth=cfg.depth)
        self.receiver = VisionReceiver(**options)
        self.seq = 0
        self.pending = deque()
        self.latency = []
        self.image = None
        if self.mode=='mock':
            self.source = MockVision(hz=cfg.hz,delay=cfg.delay,seed=cfg.seed,drop=cfg.drop,
               occlusions=cfg.occlusions,jitter=cfg.jitter,kind=cfg.kind,frame=cfg.frame,**options)
        elif self.mode=='image':
            from vision_grasp.perception.image_pose import estimate_pose
            self.process = estimate_pose
            self.source = RGBDCamera(model)
        elif self.mode=='zmq':
            self.source = ZmqSource(cfg.endpoint)
        elif self.mode=='replay':
            self.source = ReplaySource(cfg.replay)
        else:
            raise ValueError('Unknown mode')
        self.out.callback(self.source.close)
        if cfg.publish:
            self.image = ImageWorker(model,cfg.publish,cfg.episode)
            self.out.callback(self.image.close)
        self.rec = None
        if cfg.detail:
            path = Path(cfg.out)/'observations.jsonl'
            if cfg.replay and Path(cfg.replay).resolve()==path.resolve():
                raise ValueError('Use a separate --out for replay')
            self.rec = PoseRecorder(path)
            self.out.callback(self.rec.close)

    def capture(self,w,obs):
        t,d = obs.time,w.d
        if self.mode=='mock':
            self.source.capture(t,d.xpos[w.target],d.xmat[w.target].reshape(3,3),obs.qpos[:3],obs.base_R)
        if t+1e-8 >= self.seq/self.cfg.hz:
            self.seq += 1
            if self.image:
                self.image.submit(d,self.seq)
            if self.mode=='image':
                frame = self.source.capture(d,self.seq,episode=self.cfg.episode)
                self.pending.append((t+self.cfg.delay,self.process(frame)))

    def update(self,obs):
        t = obs.time
        self.receiver.remember(t,obs.qpos[:3],obs.base_R)
        if self.mode=='image':
            messages = []
            while self.pending and self.pending[0][0]<=t+1e-9:
                messages.append(self.pending.popleft()[1])
        else:
            messages = self.source.poll(t)
        for msg in messages:
            if self.receiver.ingest(msg,t):
                self.latency.append(t-msg['capture_ns']*1e-9)
            if self.rec:
                try:
                    self.rec.write(msg,t)
                except (ValueError,TypeError):
                    self.receiver.stats['unrecordable'] += 1
        return self.receiver.predict(t)

    def summary(self):
        return dict(arrival_latency_ms=distribution(self.latency),
                    published_images=self.image.sent if self.image else 0,
                    dropped_images=self.image.dropped if self.image else 0,
                    malformed_packets=getattr(self.source,'malformed',0))

    def close(self):
        self.out.close()
