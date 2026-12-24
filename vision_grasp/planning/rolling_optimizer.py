"""Condensed linear MPC for synchronized axial progress; the arm QP tracks the output."""
import numpy as np


class FeedMPC:
    """Predict tracking lag with first-order speed response, using both TCPs.

    Optimize the six upcoming normalized feed commands. A loop applies just
    the first command at 20 Hz. Hard geometric interlocks have priority.
    """
    def __init__(self, n=6, step=.05):
        self.n,self.step = n,step
        self.diff = np.eye(n)-np.eye(n,k=-1)
        self.response = np.tril(.55*.45**np.maximum(0,np.arange(n)[:,None]-np.arange(n)))
        self.free = .45**np.arange(1,n+1)
        self.integration = step*np.tril(np.ones((n,n)))
        self.pred = self.integration @ (np.eye(n)-self.response)
        self.u = np.ones(n)
        self.last = -1.
        self.calls = 0
        self.predicted_mm = 0.

    def command(self,t,error,relative,nominal,cap,previous):
        if t-self.last<self.step-1e-8:
            return min(cap,float(self.u[0]))
        self.last = t
        self.calls += 1
        # Convert to millimeters. Forward axial error e follows e' = v_cmd-v_act.
        free = (1.-4.*self.step)**np.arange(1,self.n+1)
        b = np.outer(free,1000*error)-np.outer(self.integration@self.free,1000*relative)
        F = 1000*nominal*self.pred
        H = np.eye(self.n)+.18*F.T@F+.22*self.diff.T@self.diff
        g = np.ones(self.n)-.18*F.T@b.mean(axis=1)
        g[0] += .22*previous
        # Strongly convex box QP, warm-started along the receding horizon.
        step = 1./np.linalg.norm(H,ord=np.inf)
        u = np.r_[self.u[1:],self.u[-1]]
        for _ in range(12):
            u = np.minimum(cap,np.maximum(0.,u-step*(H@u-g)))
        self.predicted_mm = float(np.max(abs(b+(F@u)[:,None])))
        self.u = u
        return float(u[0])
