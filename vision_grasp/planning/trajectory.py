"""Analytical C² time laws. Units in seconds."""
import numpy as np


def blend(t, duration):
    u = min(max(t/duration, 0.), 1.)
    return (u**3*(10-15*u+6*u*u), 30*(u*(1-u))**2/duration,
            60*u*(1-u)*(1-2*u)/duration**2)


class Quintic:
    """Preserve initial position, velocity and acceleration. Finish at rest."""
    def __init__(self, t, duration, start, goal, vel=0., acc=0.):
        self.t, self.duration = t,duration
        self.p = np.array(start)
        self.v = vel*duration
        self.a = .5*acc*duration**2
        delta = goal-self.p
        self.c3 = 10*delta-6*self.v-3*self.a
        self.c4 = -15*delta+8*self.v+3*self.a
        self.c5 = 6*delta-3*self.v-self.a

    def at(self,t):
        u = min(max((t-self.t)/self.duration,0.),1.)
        p = self.p + u*(self.v+u*(self.a+u*(self.c3+u*(self.c4+u*self.c5))))
        v = self.v+u*(2*self.a+u*(3*self.c3+u*(4*self.c4+5*u*self.c5)))
        a = 2*self.a+u*(6*self.c3+u*(12*self.c4+20*u*self.c5))
        return p, v/self.duration, a/self.duration**2
