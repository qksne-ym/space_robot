"""Dual site IK with a free tool roll. Only the estimated scene is used."""
from dataclasses import dataclass
import mujoco as mj
import numpy as np
from check.model import ARMS, SITES
from vision_grasp.control.visual_servo import skew


@dataclass
class Solution:
    q: np.ndarray
    sigma: float
    margin: float


class DualIK:
    """Use MuJoCo's analytical site Jacobians on a private kinematic state."""
    def __init__(self, model):
        self.m = model
        self.d = mj.MjData(model)
        joints = [model.joint(n).id for n in ARMS]
        self.qi = model.jnt_qposadr[joints]
        self.vi = model.jnt_dofadr[joints]
        self.lo, self.hi = model.jnt_range[joints].T
        self.sites = [model.site(n).id for n in SITES]
        self.j = np.zeros((2, 6, model.nv))
        self.eye = np.eye(14)

    def seeds(self, q0, previous=None, random_count=2):
        if previous is not None:
            yield 'previous', previous.copy()
        wrist = q0.copy()
        wrist[[5, 12]] = [2.98, 3.32]
        yield 'wrist', wrist
        alt = wrist.copy()
        alt[7:] = [-.5,-.6,1.65,1.8,2.5,-.1,0.]
        yield "right_fold", alt.copy()
        alt[:7] = [.8,1.25,-1.33,1.48,1.66,.04,0.]
        yield "dual_fold", alt.copy()
        alt[7:] = wrist[7:]
        yield "left_fold", alt
        for sign in (1, -1):
            q = wrist.copy()
            q[[0, 7]] -= sign*.7
            q[[2, 9]] += sign*1.1
            q[[4, 11]] -= sign*.5
            yield 'elbow'+str(sign), q
            q = wrist.copy()
            q[[4, 11]] += sign*1.45
            q[[6, 13]] -= sign*.8
            yield 'roll'+str(sign), q
        yield 'current', q0.copy()
        yield 'center', .5*(self.lo+self.hi)
        rng = np.random.default_rng(28)
        for i in range(random_count):
            yield 'random'+str(i), np.clip(wrist+rng.uniform(-1.,1.,14), self.lo+.1, self.hi-.1)

    def solve(self, state, seed, target, axis, *, iterations=32, tol=.00010):
        d = self.d
        d.qpos[:27] = state
        q = np.clip(seed, self.lo+.045, self.hi-.045)
        for _ in range(iterations):
            d.qpos[self.qi] = q
            mj.mj_fwdKinematics(self.m,d)
            z = d.site_xmat[self.sites].reshape(2,3,3)[:,:,2]
            for i, site in enumerate(self.sites):
                mj.mj_jacSite(self.m,d,self.j[i,:3],self.j[i,3:],site)
                self.j[i,3:] = -.25*skew(z[i])@self.j[i,3:]
            A = self.j.reshape(12,-1)[:,self.vi]
            err = np.hstack((target-d.site_xpos[self.sites],.25*(axis-z))).ravel()
            if err@err < tol**2:
                return Solution(q, float(np.linalg.svd(A,compute_uv=False)[9]),
                                float(min((q-self.lo).min(),(self.hi-q).min())))
            dq = np.linalg.solve(A.T@A+.006**2*self.eye,A.T@err)
            nxt = np.clip(q+dq/max(1., np.max(abs(dq))/.26),self.lo+.045,self.hi-.045)
            if np.max(abs(q-nxt)) < 1e-7:
                return None
            q = nxt
        return None
