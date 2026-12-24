"""Only the simulator and the independent evaluator can see both vehicles."""
from dataclasses import dataclass
from contextlib import contextmanager
import fcntl
import numpy as np
import mujoco as mj

from check.model import ARMS, Bridge, home
from vision_grasp.config.settings import ROOT, SCENE, FINGERS, PADS, SITES


@contextmanager
def open_bridge(m):
    # Legacy constructor exports a shared intermediate URDF. Serialize the
    # load only, not simulation, for multi-process Monte Carlo runs.
    with (ROOT/'build/bridge.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        bridge = Bridge(m)
    with bridge:
        yield bridge


@dataclass
class Touch:
    load: np.ndarray       # per-pad normal load in N
    force: np.ndarray      # resultant world force on each hand in N
    bumper: bool           # non-pad contact involving the servicer
    shear: np.ndarray      # per-pad tangential load in N

    @classmethod
    def empty(cls):
        return cls(np.zeros(6), np.zeros((2,3)), False, np.zeros(6))


@dataclass
class RobotState:
    time: float
    qpos: np.ndarray
    qvel: np.ndarray
    z: np.ndarray
    base_R: np.ndarray
    touch: Touch


class World:
    def __init__(self, cfg, model=None):
        m = self.m = model if model is not None else mj.MjModel.from_xml_path(str(SCENE))
        self.cfg = cfg
        m.opt.timestep = cfg.sample_s / cfg.substeps
        d = self.d = home(m)
        if (m.joint('target_free').qposadr[0], m.joint('target_free').dofadr[0]) != (27,26):
            raise ValueError('Expected the original two-vehicle tree')
        d.joint('target_free').qpos[:3] += cfg.offset
        d.joint('target_free').qvel[:] = (*cfg.velocity, *cfg.rotation)
        self.target = m.body('target_satellite').id
        self.base = m.body('satellite').id
        self.active = [m.actuator(n).id for n in ARMS+FINGERS]
        self.pads = {m.geom(n).id:i for i,n in enumerate(PADS)}
        self.servicer = m.body_rootid[m.geom_bodyid] == self.base
        self.sites = np.array([m.site(n).id for n in SITES])
        self.touch = Touch.empty()
        self.peak = 0.
        self.k = 0
        mj.mj_forward(m,d)

    def sense(self):
        d = self.d
        mj.mj_step1(self.m, d)
        # Copies exclude target and wing states. qpos starts with base xyz,wxyz.
        return RobotState(float(d.time),d.qpos[:27].copy(),d.qvel[:26].copy(),
                          d.site_xmat[self.sites].reshape(2,3,3)[:,:,2],
                          d.xmat[self.base].reshape(3,3).copy(),self.touch)

    def read_tactile(self):
        touch = Touch.empty()
        d, m = self.d, self.m
        if d.ncon:
            buf = np.empty(6)
            for i, con in enumerate(d.contact):
                a,b = con.geom
                if a not in self.pads and b not in self.pads:
                    if self.servicer[a] or self.servicer[b]:
                        touch.bumper = True
                    continue
                mj.mj_contactForce(m,d,i,buf)
                for g, sign in ((a,-1.),(b,1.)):
                    if g in self.pads:
                        j = self.pads[g]
                        touch.load[j] += max(0.,buf[0])
                        touch.shear[j] += np.hypot(buf[1],buf[2])
                        touch.force[j//3] += sign * con.frame.reshape(3,3).T @ buf[:3]
        return touch

    def advance(self, arm, fingers, pulse=False):
        m,d = self.m,self.d
        d.ctrl[self.active] = np.r_[arm,fingers]
        # A test-only external disturbance, never an action from the controller.
        d.xfrc_applied[self.target,1] = self.cfg.push if pulse else 0.
        self.contacts = []
        self.peak = 0.
        for sub in range(self.cfg.substeps):
            if sub:
                mj.mj_step1(m,d)
            mj.mj_step2(m,d)
            self.touch = self.read_tactile()
            self.peak = max(self.peak, self.touch.load.max())
            if d.ncon:
                self.contacts.extend(map(tuple,d.contact.geom))
        self.k += 1
        if d.warning.number.any() or abs(d.time-self.k*self.cfg.sample_s) > 1e-7 or not np.isfinite(d.qvel).all():
            raise FloatingPointError('MuJoCo warning, invalid time or state')
