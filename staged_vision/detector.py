"""Independent disk face measurements from calibrated optical RGB and Z depth.

The body pose locates the search windows. The actual centers come from metric
circle fits to depth/color edges, with the visible cap fitted separately.
"""

import numpy as np

from vision_grasp.estimation.predictor import from_xyzw
from vision_grasp.perception.image_pose import Unobserved, estimate_pose
from vision_grasp.perception.vision_receiver import OFFSETS
from vision_grasp.sim.camera import Frame

RADIUS = 0.052
HALF_LENGTH = 0.011
SIDES = ("L", "R")


def _rays(u, v, K):
    return np.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)), -1)


def _window(frame, K, face):
    """Include a search margin and the extra perspective stretch off axis."""
    if not np.isfinite(face).all() or face[2] < 0.35:
        raise Unobserved("behind_camera")
    u, v, _ = K @ (face / face[2])
    pad = np.ceil(1.65 * RADIUS * max(K[0, 0], K[1, 1]) / face[2])
    height, width = frame.depth.shape
    if u + pad < 0 or v + pad < 0 or u - pad >= width or v - pad >= height:
        raise Unobserved("outside_image")
    x, y = max(0, int(u - pad)), max(0, int(v - pad))
    region = np.s_[y : int(v + pad + 1), x : int(u + pad + 1)]
    z = frame.depth[region]
    r, g, b = frame.rgb[region].astype(float).transpose(2, 0, 1)
    silver = (r > 100) & (abs(b - r) < 28) & (abs(g - r) < 20)
    j, i = np.indices(z.shape)
    return _rays(i + x, j + y, K), z, silver


def _fit_face(rays, z, silver, face, axis):
    # Exclude the mounting shaft, dark cylinder wall and nearer fingers.
    mask = silver & np.isfinite(z) & (z > 0)
    residual = z * (rays @ axis) - face @ axis
    keep = mask & (abs(residual) < 0.009)
    for tol in (0.0015, 0.0006, 0.0003):
        if keep.sum() < 80:
            raise Unobserved("occluded")
        points = rays[keep] * z[keep, None]
        mean = points.mean(axis=0)
        centered = points - mean
        vals, vecs = np.linalg.eigh(centered.T @ centered / len(points))
        n = vecs[:, 0]
        if n @ axis < 0:
            n = -n
        if vals[1] < 0.004**2 or n @ axis < 0.995:
            raise Unobserved("unstable_plane")
        h = mean @ n
        residual = z * (rays @ n) - h
        keep = mask & (abs(residual) < tol)
    if keep.sum() < 80 or np.sqrt(np.mean(residual[keep] ** 2)) > 0.0003:
        raise Unobserved("rough_face")
    return n, h, keep, residual


def _rim(rays, face_mask, residual, n, h):
    """Only count edges with background on the outside, never an occluder."""
    boundary = []
    for dim in (0, 1):
        a = np.moveaxis(face_mask, dim, 0)
        depth = np.moveaxis(residual, dim, 0)
        view = np.moveaxis(rays, dim, 0)
        edge = (a[:-1] & ~a[1:] & (depth[1:] > 0)) | (a[1:] & ~a[:-1] & (depth[:-1] > 0))
        boundary.append(0.5 * (view[:-1][edge] + view[1:][edge]))
    directions = np.vstack(boundary)
    if len(directions) < 28 or np.any(directions @ n < 0.3):
        raise Unobserved("short_arc")
    return directions * (h / (directions @ n))[:, None]


def _circle(points, face, n, h):
    """Robust fixed-radius fit in the observed plane, including partial arcs."""
    u = np.cross(n, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    axes = np.column_stack((u, np.cross(n, u)))
    origin = face + (h - face @ n) * n
    xy = (points - origin) @ axes
    center = np.zeros(2)
    for scale in (0.008, 0.003, 0.002):
        delta = xy - center
        r = np.linalg.norm(delta, axis=1)
        A = delta / np.maximum(r[:, None], 1e-6)
        error = r - RADIUS
        W = A.T / (1 + (error / scale) ** 2)
        center += np.linalg.solve(W @ A, W @ error)
    delta = xy - center
    error = np.linalg.norm(delta, axis=1) - RADIUS
    keep = abs(error) < 0.002
    if keep.sum() < max(28, 0.75 * len(points)):
        raise Unobserved("poor_circle")
    angles = np.arctan2(*delta[keep, ::-1].T)
    bins = np.histogram(angles, bins=24, range=(-np.pi, np.pi))[0]
    arc = np.count_nonzero(bins >= 2) / len(bins)
    rms = np.sqrt(np.mean(error[keep] ** 2))
    if arc < 1 / 3 or rms > 0.0011:
        raise Unobserved("short_or_noisy_arc")
    return origin + axes @ center, arc, rms


def measure(frame: Frame, K: np.ndarray, center: np.ndarray, axis: np.ndarray) -> dict:
    """Fit one disk using the supplied ROI prior. Axis points into the target."""
    face = center - HALF_LENGTH * axis
    rays, z, silver = _window(frame, K, face)
    n, h, keep, residual = _fit_face(rays, z, silver, face, axis)
    rim = _rim(rays, keep, residual, n, h)
    front, arc, rms = _circle(rim, face, n, h)
    # Area Jacobian of perspective projection on an inclined plane.
    area = np.pi * RADIUS**2 * K[0, 0] * K[1, 1] * h / front[2] ** 3
    visible = float(np.clip(keep.sum() / area, 0, 1))
    if visible < 0.16:
        raise Unobserved("occluded")
    quality = np.sqrt(arc * visible) * min(1.0, 0.0008 / max(rms, 1e-8))
    return dict(
        p_m=(front + HALF_LENGTH * n).tolist(),
        normal=n.tolist(),
        visible=visible,
        arc=arc,
        rms_m=float(rms),
        quality=float(quality),
    )


def detect(frame: Frame) -> dict:
    """Extend a v1 panel packet with optional, same-exposure disk features."""
    packet = estimate_pose(frame)
    if not packet["valid"]:
        return packet
    body = packet["poses"][0]
    R = from_xyzw(body["q_xyzw"])
    centers = np.array(body["p_m"]) + OFFSETS @ R.T
    features = {}
    for side, center in zip(SIDES, centers, strict=True):
        try:
            features[side] = measure(frame, np.asarray(frame.meta["K"]), center, R[:, 0])
        except (Unobserved, np.linalg.LinAlgError) as exc:
            features[side] = {"reason": str(exc)}
    return dict(packet, disk_features=features)
