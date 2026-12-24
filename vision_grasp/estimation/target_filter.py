"""A fixed-lag, constant-velocity ESKF for a rigid target.

The retained snapshots are posterior states at exposure times, never at
delivery times. Camera corrections can therefore arrive out of order.
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np

from .predictor import Estimate, exp, left_jacobian, log

OBS = np.array([0, 1, 2, 6, 7, 8])
I3 = np.eye(3)
I12 = np.eye(12)


@dataclass(frozen=True)
class Observation:
    t: float
    p: np.ndarray
    R: np.ndarray
    cov: np.ndarray


@dataclass(frozen=True)
class _State:
    t: float
    p: np.ndarray
    v: np.ndarray
    R: np.ndarray
    w: np.ndarray
    P: np.ndarray


def _initialize(z):
    P = np.zeros((12, 12))
    P[np.ix_(OBS, OBS)] = z.cov
    P[3:6, 3:6] = .06**2 * I3
    P[9:, 9:] = .18**2 * I3
    return _State(z.t, z.p, np.zeros(3), z.R, np.zeros(3), P)


class TargetFilter:
    """12D tangent covariance ordered [dp, dv, dtheta, domega] in world axes.

    accel_noise, angular_noise are square roots of continuous acceleration
    noise intensities. The angular noise block uses a short-step approximation.
    """

    def __init__(self, accel_noise=.00045, angular_noise=.001,
                 gate=30., lag=1., reacquire_gap=.7):
        self.noise = np.array([accel_noise, angular_noise])**2
        self.gate, self.lag, self.reacquire_gap = gate, lag, reacquire_gap
        self.times = []
        self.obs = []
        self.states = []
        self.last_nis = 0.
        self.count = 0
        self.streak = 0
        self.last_break = -np.inf

    def _propagate(self, x, t):
        dt = t-x.t
        if dt < -1e-9:
            raise ValueError("negative prediction interval")
        if dt <= 0:
            return x
        phi = x.w*dt
        A = exp(phi)
        F = I12.copy()
        F[:3, 3:6] = dt*I3
        F[6:9, 6:9] = A
        F[6:9, 9:] = dt*left_jacobian(phi)
        P = F @ x.P @ F.T
        # Closed form integral for continuous white acceleration.
        for j, intensity in zip((0, 6), self.noise):
            p = slice(j, j+3)
            v = slice(j+3, j+6)
            h = (intensity*dt)*I3
            P[p, p] += h*(dt**2/3)
            P[p, v] += h*(dt/2)
            P[v, p] += h*(dt/2)
            P[v, v] += h
        return _State(t, x.p+dt*x.v, x.v, A @ x.R, x.w, P)

    def _correct(self, prev, z, *, check_gate):
        x = self._propagate(prev, z.t)
        residual = np.empty(6)
        residual[:3] = z.p-x.p
        residual[3:] = log(z.R @ x.R.T)
        PHt = x.P[:, OBS]
        S = PHt[OBS, :] + z.cov
        if check_gate:
            self.last_nis = float(residual @ np.linalg.solve(S, residual))
            if not self.last_nis <= self.gate:
                return None
        K = np.linalg.solve(S, PHt.T).T
        dx = K @ residual
        # Joseph form, then reset the covariance on the new SO(3) tangent.
        I_KH = I12.copy()
        I_KH[:, OBS] -= K
        P = I_KH @ x.P @ I_KH.T + K @ z.cov @ K.T
        G = left_jacobian(dx[6:9])
        P[6:9, :] = G @ P[6:9, :]
        P[:, 6:9] = P[:, 6:9] @ G.T
        return _State(z.t, x.p+dx[:3], x.v+dx[3:6],
                      exp(dx[6:9]) @ x.R, x.w+dx[9:], (P+P.T)*.5)

    def lost(self, t):
        """An explicit missed measurement interrupts the confirmation run."""
        self.last_break = max(t, self.last_break)
        if not self.times or t >= self.times[-1]:
            self.streak = 0

    def observe(self, z):
        """Insert an observation. Return an event name for the receiver log."""
        if self.times and z.t-self.times[-1] > self.reacquire_gap:
            self.times.clear()
            self.states.clear()
            self.obs.clear()
            self.streak = 0
        k = bisect_left(self.times, z.t)
        if k < len(self.times) and abs(z.t-self.times[k]) < 1e-9:
            return 'duplicate'
        if k and z.t-self.times[k-1] < 1e-9:
            return 'duplicate'
        if self.times and z.t < self.times[-1]-self.lag:
            return 'stale'
        if k == 0:
            if self.states:
                # Very first frame arrived late. Test it against the earliest
                # accepted pose before changing the prior.
                if self._correct(_initialize(z), self.obs[0], check_gate=True) is None:
                    return 'outlier'
            state = _initialize(z)
        else:
            state = self._correct(self.states[k-1], z, check_gate=True)
            if state is None:
                self.lost(z.t)
                return 'outlier'
        newest = k == len(self.times)
        if newest and z.t > self.last_break:
            if self.times and z.t-self.times[-1] > .25:
                self.streak = 0
            self.streak += 1
        self.times.insert(k, z.t)
        self.obs.insert(k, z)
        self.states.insert(k, state)
        # Replay only the already accepted later measurements, in exposure order.
        for j in range(k+1, len(self.obs)):
            self.states[j] = self._correct(self.states[j-1], self.obs[j], check_gate=False)
        # Retain one state preceding the lag window as a propagation anchor.
        discard = max(0, bisect_right(self.times, self.times[-1]-self.lag)-1)
        if discard:
            del self.times[:discard], self.obs[:discard], self.states[:discard]
        self.count += 1
        return 'accepted'

    def predict(self, t):
        if not self.states:
            return None
        x = self._propagate(self.states[-1], t)
        # For a correlated 3D error, the principal standard deviation bounds
        # the uncertainty in any unit direction.
        sp = np.sqrt(max(0., np.linalg.eigvalsh(x.P[:3, :3])[-1]))
        sr = np.sqrt(max(0., np.linalg.eigvalsh(x.P[6:9, 6:9])[-1]))
        return Estimate(x.p.copy(), x.R.copy(), x.v.copy(), x.w.copy(),
                        max(0., t-self.times[-1]), self.count, self.streak,
                        float(sp), float(sr), x.P.copy(), t)
