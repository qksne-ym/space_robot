"""Translation admittance, common motion plus limited inter-hand correction."""
import numpy as np


class Compliance:
    def __init__(self, dt):
        self.dt = dt
        self.v = np.zeros((2,3))
        self.x = self.v.copy()
        self.force = self.v.copy()

    def update(self, wrench):
        self.force += self.dt/(.035+self.dt)*(wrench-self.force)
        common = self.force.mean(axis=0)
        # Accelerate with external forces. More damping on differential motion.
        drive = common+.45*(self.force-common)
        self.v += self.dt*(drive - 260*self.v - 160*self.x)/14.
        self.v = np.clip(self.v,-.012,.012)
        self.x = np.clip(self.x+self.dt*self.v,-.004,.004)
        return self.x,self.v
