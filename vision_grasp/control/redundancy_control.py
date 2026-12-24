"""Constrained free-flight servo with a tangent-space posture objective."""
import numpy as np
from vision_grasp.control.arm_controller import Arms
from vision_grasp.control.visual_servo import task_vector
from vision_grasp.control.singularity_avoidance import PostureObjective, damping, posture_rate
from vision_grasp.planning.manipulability import decompose


class RedundantArms(Arms):
    def __init__(self, model, bridge, dt):
        super().__init__(model, bridge, dt)
        self.optimization = True
        self.objective = PostureObjective(model, self.qi, self.vi)
        self.sigma = 0.
        self.gradient = np.zeros(14)
        self.secondary = np.zeros(14)
        self.gradient_updates = 0
        self._last = -np.inf

    def update(self, obs):
        super().update(obs)
        self.A, spectrum, self.basis = decompose(self.Jfree, self.z)
        self.sigma = float(spectrum[-1])
        self._time, self._pos = obs.time, obs.qpos

    def servo(self, vp, vz, guard, contact=False, roll=None):
        # Under load keep the validated tactile/roll servo. Its Jacobian uses
        # measured base motion, not the free-flight momentum constraint.
        if contact or not self.optimization:
            self.secondary.fill(0.)
            return super().servo(vp, vz, guard, contact, roll)

        N = self.basis
        if self._time - self._last >= .05 - 1e-9:
            self.gradient = self.objective.projected_gradient(self._pos, N)
            self._last = self._time
            self.gradient_updates += 1
        # Reproject every tick, even when the previous gradient is reused.
        P = N @ N.T
        self.secondary = P @ posture_rate(self.gradient, self.q, self.limits)
        drift = (self.v - self.Jfree @ self.qd).reshape(2,6)
        target = task_vector(vp-drift[:,:3], vz-np.cross(drift[:,3:], self.z))
        B = self.B[:, self.cols-6]
        d2, smooth, posture = damping(self.sigma)**2, .00006, .001
        H = (self.A.T @ self.A + (d2+smooth)*np.eye(14)
             + .003*(B.T @ B) + posture*P)
        f = self.A.T @ target + smooth*self.rate + posture*self.secondary
        rate = self._solve(H, f, guard)
        return np.clip(self.q+(self.kv*rate+self.bias)/self.kp, self.low, self.high)
