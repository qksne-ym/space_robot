"""Local estimate correction from loaded pads on the known 52 mm disk sidewalls."""
from dataclasses import replace

import mujoco as mj
import numpy as np

from vision_grasp.config.settings import PADS
from vision_grasp.estimation.predictor import exp
from vision_grasp.planning.grasp_planner import OFFSETS


class ContactUpdate:
    """Constrain two transverse offsets and common roll. Axial and tilt remain visual."""
    def __init__(self,model):
        self.model = model
        self.d = mj.MjData(model)
        self.pads = [model.geom(n).id for n in PADS]
        self.levers = np.repeat(OFFSETS,3,axis=0)
        self.count = 0
        self.peak = 0.

    def correct(self,obs,est):
        active = obs.touch.load>.15
        if est is None or not active.any():
            return est
        self.d.qpos[:27] = obs.qpos
        mj.mj_fwdKinematics(self.model,self.d)
        pts = (self.d.geom_xpos[self.pads][active]-est.p)@est.R
        levers = self.levers[active]
        g = pts-levers
        # Reject contacts inconsistent with a disk sidewall. Do not use any
        # object identifiers from the physics engine to decide correspondence.
        if np.max(abs(g[:,0]))>.015:
            return est
        radial = np.linalg.norm(g[:,1:],axis=1)
        if np.min(radial)<.046 or np.max(radial)>.086:
            return est
        normals = g[:,1:]/radial[:,None]
        A = np.column_stack((normals,normals[:,1]*levers[:,1]/.29))
        delta = np.linalg.solve(A.T@A+.02*np.eye(3), A.T@(radial-.066))
        if np.linalg.norm(delta)>.016:
            return est
        roll = delta[2]/.29
        R = est.R@exp(np.array([roll,0.,0.]))
        center = np.array([-.63,0.,-.2])
        p = est.p+est.R[:,1:]@delta[:2]+(est.R-R)@center
        self.count += 1
        self.peak = max(self.peak,float(np.linalg.norm(delta)))
        return replace(est,p=p,R=R)
