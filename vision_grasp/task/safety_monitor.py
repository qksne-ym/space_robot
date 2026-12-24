"""Short-horizon geometric check from measured velocities and estimated target twist."""
import mujoco as mj
import numpy as np


class SafetyMonitor:
    def __init__(self,model,guard):
        self.m,self.guard = model,guard
        self.state = model.qpos0.copy()
        self.v = np.zeros(model.nv)
        self.last = -1.
        self.clear = True
        self.calls = 0

    def forecast(self,obs,est):
        if obs.time-self.last < .05-1e-8:
            return self.clear
        self.calls += 1
        self.last = obs.time
        self.clear = True
        self.v[:26] = obs.qvel
        for h in (.15,.30):
            self.state[:27] = obs.qpos
            mj.mj_integratePos(self.m,self.state,self.v,h)
            p,R = est.ahead(h)
            if not self.guard.clear(self.state[:27],p,R,allow_pads=False,margin=.001):
                self.clear = False
                break
        return self.clear
