"""Small, unit-aware SO(3) helpers. Matrices map local vectors to the world."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def exp(rotvec):
    """Rotation vector (radians) to a rotation matrix."""
    a = float(rotvec @ rotvec)
    W = skew(rotvec)
    if a < 1e-10:
        s, c = 1-a/6, .5-a/24
    else:
        angle = np.sqrt(a)
        s, c = np.sin(angle)/angle, (1-np.cos(angle))/a
    return np.eye(3) + s*W + c*(W @ W)


def left_jacobian(rotvec):
    a = float(rotvec @ rotvec)
    W = skew(rotvec)
    if a < 1e-8:
        c, k = .5-a/24, 1./6-a/120
    else:
        angle = np.sqrt(a)
        c, k = (1-np.cos(angle))/a, (angle-np.sin(angle))/(angle*a)
    return np.eye(3) + c*W + k*(W @ W)


def quat_xyzw(R):
    q = np.empty(4)
    mj.mju_mat2Quat(q, np.asarray(R, dtype=float).ravel())
    if q[0] < 0.:
        q = -q
    return np.array([q[1], q[2], q[3], q[0]])


def from_xyzw(q):
    xyzw = np.asarray(q, dtype=float)
    if xyzw.shape != (4,):
        raise ValueError("quaternion shape")
    n = np.linalg.norm(xyzw)
    if not .98 < n < 1.02:
        raise ValueError("expected a unit quaternion")
    out = np.empty(9)
    mj.mju_quat2Mat(out, xyzw[[3, 0, 1, 2]]/n)
    return out.reshape(3, 3)


def log(R):
    """Shortest rotation, robust to a sign change in the wire quaternion."""
    q = quat_xyzw(R)
    s = np.linalg.norm(q[:3])
    return q[:3]*(2. if s < 1e-10 else 2*np.arctan2(s, q[3])/s)


@dataclass(frozen=True)
class Estimate:
    """Prediction snapshot. v and omega are in world axes, in m/s and rad/s."""
    p: np.ndarray
    R: np.ndarray
    v: np.ndarray
    omega: np.ndarray
    age: float
    count: int
    streak: int
    sigma_p: float
    sigma_r: float
    cov: np.ndarray
    time: float

    def ahead(self, dt):
        """Short horizon extrapolation for planning, no filter mutation."""
        return self.p+self.v*dt, exp(self.omega*dt) @ self.R
