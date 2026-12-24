"""World-frame, left-error propagation from the target to both tool goals."""
import math

import numpy as np

from vision_grasp.config.settings import DEPTH
from vision_grasp.estimation.predictor import exp, left_jacobian, skew
from vision_grasp.perception.vision_receiver import OFFSETS

# Fallback for a V1 Estimate without adaptive process intensities.
_V1_NOISE = (.00045**2, .001**2)
_I = np.eye(3)


def _project(est, depth, ahead):
    if ahead < 0 or depth < 0 or not (math.isfinite(ahead) and math.isfinite(depth)):
        raise ValueError("depth and prediction horizon must be nonnegative and finite")
    # y = [dp(h), dtheta(h)] = F [dp, dv, dtheta, dw] + process noise.
    # Full matrix products preserve cross-correlations, e.g. after a disk update.
    if ahead:
        phi = est.omega * ahead
        A = exp(phi)
        R = A @ est.R
        F = np.zeros((6, 12))
        F[:3, :3], F[:3, 3:6] = _I, ahead * _I
        F[3:, 6:9], F[3:, 9:] = A, ahead * left_jacobian(phi)
        C = F @ est.cov @ F.T
        q_p, q_r = getattr(est, 'process_noise', _V1_NOISE)
        # Continuous white acceleration. h³/3 is exact in translation and
        # bounds the angular integral because ||J_left||_2 <= 1.
        C[:3, :3] += (q_p * ahead**3 / 3) * _I
        C[3:, 3:] += (q_r * ahead**3 / 3) * _I
    else:
        R = est.R
        indices = (0, 1, 2, 6, 7, 8)
        C = est.cov[np.ix_(indices, indices)]
    levers = OFFSETS @ R.T - depth * R[:, 0]
    J = np.empty((2, 3, 6))
    J[:, :, :3] = _I
    J[0, :, 3:] = -skew(levers[0])
    J[1, :, 3:] = -skew(levers[1])
    return R, J @ C @ J.transpose(0, 2, 1)


def point_covariances(est, depth=DEPTH, ahead=0.):
    """Two 3x3 world-frame covariances in m². Use depth=0 for disk centers."""
    return _project(est, depth, ahead)[1]


def budget(est, depth=DEPTH, ahead=0.):
    """Return (worst lateral, worst axial) directional 3-sigma widths in m.

    Each width is maximized over left and right TCPs separately. This is not
    a joint probability guarantee for either TCP or the whole trajectory.
    """
    R, world = _project(est, depth, ahead)
    local = R.T @ world @ R
    # Closed form of the largest eigenvalue in each transverse plane.
    a, b, d = local[:, 1, 1], local[:, 1, 2], local[:, 2, 2]
    radial = .5 * (a + d + np.hypot(a - d, 2*b))
    return (3*math.sqrt(max(float(radial.max()), 0.)),
            3*math.sqrt(max(float(local[:, 0, 0].max()), 0.)))


def ready(est):
    """Statistical permission for a first intercept search, not for closure.

    The caller must also check current stream freshness and motion limits.
    """
    if est is None or est.count < 8 or est.streak < 5 or not 0 <= est.age <= .30:
        return False
    if not (est.sigma_p <= .0015 and est.sigma_r <= .007
            and np.isfinite(est.cov).all()):
        return False
    if (np.linalg.eigvalsh(est.cov[3:6, 3:6])[-1] > .0011**2 or
            np.linalg.eigvalsh(est.cov[9:, 9:])[-1] > .0019**2):
        return False
    lateral, axial = budget(est, depth=.15, ahead=5.4)
    return lateral <= .040 and axial <= .035
