"""V2 adaptive ESKF. Reuses V1's delayed updates, outlier gate and SO(3) reset."""
from dataclasses import dataclass, replace

import numpy as np

from vision_grasp.estimation.predictor import Estimate, log
from vision_grasp.estimation.target_filter import OBS, Observation, TargetFilter, _State


@dataclass(frozen=True)
class AdaptiveEstimate(Estimate):
    """Two values per diagnostic, translation first and then rotation."""
    process_noise: tuple   # continuous acceleration intensities, not std. dev.
    r_scale: tuple         # multipliers of the supplied measurement variances
    q_scale: tuple         # multipliers of the quiet-flight process intensities


@dataclass(frozen=True)
class _Posterior(_State):
    # All adaptation memory belongs to the exposure-time posterior. Late
    # arrivals replay these statistics just like the mean and covariance.
    raw: tuple
    innovations: tuple
    energy: np.ndarray
    r_scale: np.ndarray
    q_scale: np.ndarray


def _delta(a, b):
    return np.array([a.p - b.p, log(a.R @ b.R.T)])


def _whiten(delta, cov):
    """Normalize translation and rotation separately for noise diagnosis."""
    blocks = np.stack((cov[:3, :3], cov[3:, 3:]))
    L = np.linalg.cholesky(blocks)
    return np.linalg.solve(L, delta[..., None])[..., 0]


def _extra_Q(P, extra, dt):
    """Add the continuous white-acceleration integrals to a fresh covariance."""
    for offset, q in zip((0, 6), extra):
        if q <= 0:
            continue
        for k in range(offset, offset + 3):
            P[k, k] += q * dt**3 / 3
            P[k, k+3] += q * dt**2 / 2
            P[k+3, k] += q * dt**2 / 2
            P[k+3, k+3] += q * dt


class AdaptiveFilter(TargetFilter):
    """Adaptive measurement and motion noise for a slowly tumbling target.

    The nominal per-frame covariance still comes from the camera. Two
    different signals determine when to relax the camera or motion model.
    No simulation state or expected target trajectory is used.
    """
    def __init__(self, accel_noise=.00015, angular_noise=.00035,
                 gate=30., lag=1., reacquire_gap=.7):
        super().__init__(accel_noise, angular_noise, gate, lag, reacquire_gap)
        if not np.isfinite(self.noise).all() or min(accel_noise, angular_noise) <= 0:
            raise ValueError("Adaptive process noise amplitudes must be positive")

    def _propagate(self, x, t):
        prior = super()._propagate(x, t)
        if isinstance(x, _Posterior) and t > x.t:
            _extra_Q(prior.P, self.noise * (x.q_scale - 1.), t - x.t)
        return prior

    def _correct(self, prev, z, *, check_gate):
        dt = z.t - prev.t
        x = self._propagate(prev, z.t)
        if isinstance(prev, _Posterior) and dt <= .25:
            raw, innovations = prev.raw, prev.innovations
            energy, old_q = prev.energy, prev.q_scale
        else:
            # The first accepted state is the first raw pose. Do not use a
            # propagated posterior as a raw pose after a visibility gap.
            raw = () if isinstance(prev, _Posterior) else (
                Observation(prev.t, prev.p, prev.R, prev.P[np.ix_(OBS, OBS)]),)
            innovations = ()
            energy = old_q = np.ones(2)

        # 1. Irregular-time second differences cancel a constant twist. An
        # unexpectedly noisy camera increases R, never reduces it below the
        # packet's own covariance. Cap influence before exponential smoothing.
        if len(raw) == 2:
            a, b = raw
            ratio = dt / (b.t - a.t)
            if .25 <= ratio <= 4.:
                diff = _delta(z, b) - ratio * _delta(b, a)
                V = z.cov + (1+ratio)**2 * b.cov + ratio**2 * a.cov
                power = np.mean(_whiten(diff, V)**2, axis=1)
                energy = .88 * energy + .12 * np.minimum(power, 36.)
        r_scale = np.clip(energy - .5, 1., 16.)
        D = np.repeat(np.sqrt(r_scale), 3)
        effective = replace(z, cov=(D[:, None] * z.cov) * D[None, :])

        # 2. Sustained aligned normalized innovations suggest a maneuver.
        # A single excursion cannot trigger the boost. The final gate still
        # uses the complete joint covariance, including cross-correlation.
        S = x.P[np.ix_(OBS, OBS)] + effective.cov
        whitened = _whiten(_delta(z, x), S)
        innovations = (*innovations[-3:], whitened)
        q_scale = 1. + (old_q - 1.) * np.exp(-dt/.16)
        if len(innovations) == 4:
            block = np.asarray(innovations)
            total = np.sum(block, axis=0)
            score = np.sum(total**2, axis=1) / 4.
            support = np.min(np.sum(block * total, axis=2), axis=0)
            coherent = score > .65 * np.sum(block**2, axis=(0, 2))
            motion = ((score > 24.) & (support > .08 * score * 4.) & coherent
                      & (np.max(np.sum(block**2, axis=2), axis=0) < 80.))
            if motion.any():
                # Account for motion accumulated while gathering evidence.
                horizon = min(.30, 3. * dt)
                rms = np.minimum([.020, .060], np.sqrt(
                    np.array([S[:3, :3].trace(), S[3:, 3:].trace()]) * score
                    / (12. * horizon**3)))
                boost = np.where(motion, rms**2 / self.noise, 1.)
                q_scale = np.maximum(q_scale, boost)
                _extra_Q(x.P, self.noise * np.maximum(q_scale - old_q, 0.), horizon)

        # Zero-time propagation in the base class leaves this prior intact.
        # Rejected observations never commit the provisional noise changes.
        posterior = super()._correct(x, effective, check_gate=check_gate)
        if posterior is None:
            return None
        return _Posterior(**vars(posterior), raw=(*raw[-1:], z),
                          innovations=innovations, energy=energy,
                          r_scale=r_scale, q_scale=q_scale)

    def predict(self, t):
        estimate = super().predict(t)
        if estimate is None:
            return None
        last = self.states[-1]
        r, q = ((last.r_scale, last.q_scale) if isinstance(last, _Posterior)
                else (np.ones(2), np.ones(2)))
        return AdaptiveEstimate(**vars(estimate), process_noise=tuple(self.noise*q),
                                r_scale=tuple(r), q_scale=tuple(q))
