"""Local, servicer-only evaluation of the free-floating posture reward."""
import mujoco as mj
import numpy as np

from vision_grasp.config.settings import SITES
from vision_grasp.planning.manipulability import merit, null_gradient


def damping(sigma):
    """Smooth transition from normal tracking to a damped inverse."""
    r = np.clip((.040-sigma)/.035, 0., 1.)
    return .006 + .017*r*r*(3.-2.*r)


def posture_rate(gradient, q, limits):
    """Bound the speed of ascent and gently repel nearby joint stops."""
    ascent = .40 * gradient / np.sqrt(.12**2 + gradient @ gradient)
    low, high = limits.T
    repel = np.maximum(0., 1.-(q-low)/.65)**2 - np.maximum(0., 1.-(high-q)/.65)**2
    return ascent + .55*repel


class PostureObjective:
    """Evaluate the full generalized Jacobian on a private kinematic scratchpad."""
    def __init__(self, model, qi, vi):
        self.model, self.qi, self.vi = model, qi, vi
        self.J = np.empty((8,12,model.nv))
        self.base_rows = np.empty((8,6,model.nv))
        self.axes = np.empty((8,2,3))
        self.H = np.empty((model.nv,model.nv))
        self.d = mj.MjData(model)
        self.sites = [model.site(s).id for s in SITES]

    def values(self, samples):
        """Batch the ± perturbations for four null directions in one call."""
        d, m = self.d, self.model
        n = len(samples)
        J, H, z = self.J[:n], self.base_rows[:n], self.axes[:n]
        for i, q in enumerate(samples):
            d.qpos[self.qi] = q
            mj.mj_fwdKinematics(m, d)
            for j, site in enumerate(self.sites):
                k = 6*j
                mj.mj_jacSite(m, d, J[i,k:k+3], J[i,k+3:k+6], site)
                z[i,j] = d.site_xmat[site,2::3]
            mj.mj_makeM(m, d)
            mj.mj_fullM(m, d, self.H)
            H[i] = self.H[:6]
        # Same angular weight and row order as visual_servo.task_matrix.
        B = np.linalg.solve(H[:,:,:6], H[:,:,self.vi])
        A = (J[:,:,self.vi] - J[:,:,:6] @ B).reshape(n,2,6,14)
        A[:,:,3:,:] = .25*np.cross(A[:,:,3:,:], z[:,:,:,None], axis=2)
        return merit(np.linalg.svd(A.reshape(n,12,14), compute_uv=False))

    def value(self, q):
        return float(self.values(q[None,:])[0])

    def projected_gradient(self, qpos, basis):
        if qpos.shape != (27,):
            raise ValueError('Expected the 27 servicer coordinates only')
        self.d.qpos[:27] = qpos
        return null_gradient(self.values, qpos[self.qi], basis)
