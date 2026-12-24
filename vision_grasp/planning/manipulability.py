"""Manipulability of the two position + approach-axis tasks (rank at most ten)."""
import numpy as np
from vision_grasp.control.visual_servo import task_matrix


def sigma10(Jfree, z):
    """Smallest *expected* task singular value, including zero at rank loss."""
    return float(np.linalg.svd(task_matrix(Jfree, z), compute_uv=False)[9])


def decompose(Jfree, z):
    """Return weighted task matrix, ten singular values and 14x4 null basis.

    Keep the nominal four null directions even at a rank drop. An accidentally
    lost task direction should not be used as extra freedom by a posture servo.
    """
    A = task_matrix(Jfree, z)
    _, s, Vt = np.linalg.svd(A, full_matrices=True)
    return A, s[:10], Vt[10:].T


def merit(s, scale=.045, floor=.003):
    """Smooth log-volume reward. Weak task directions matter most."""
    return -.5 * np.log1p(scale**2 / (s[..., :10]**2 + floor**2)).sum(axis=-1)


def null_gradient(evaluate, q, basis, step=1e-4):
    """Differentiate only along tangent directions and return P grad M."""
    dq = step*basis.T
    vals = evaluate(q + np.concatenate((dq, -dq)))
    plus, minus = np.split(vals, 2)
    return basis @ ((plus-minus)/(2*step))
