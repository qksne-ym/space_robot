"""Six independent, slew-limited finger load servos."""
import numpy as np


class Hands:
    def __init__(self, cfg):
        self.dt = cfg.sample_s
        self.target = cfg.nominal_force
        self.cmd = np.zeros(6)
        self.filtered = np.zeros(6)
        self.overload = 0.
        self.slipping = 0.

    def update(self, touch, close, selected=None):
        self.filtered += self.dt/(.020+self.dt)*(touch.load-self.filtered)
        ratio = touch.shear/(touch.load+.15)
        slip = (ratio>.85) & (touch.load>1.)
        self.slipping = self.slipping+self.dt if slip.any() else 0.
        # Approach until there is a load, then integrate the load error with
        # an angle ceiling to stop winding up if a pad misses the disk.
        goal = self.target + np.where(slip,.6,0.)
        speed = np.where(self.filtered<.25,
                         np.where(self.cmd<.21,.56,.20),
                         np.clip(.055*(goal-self.filtered),-.32,.22))
        if not close:
            speed.fill(-.72)
        if selected is not None:
            speed[~selected] = -.72
        self.cmd = np.clip(self.cmd+self.dt*speed,0.,.38)
        return self.cmd.copy()
