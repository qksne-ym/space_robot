"""Fuse simultaneous panel and circular-disk constraints once per exposure."""

from dataclasses import dataclass, field

import numpy as np

from vision_grasp.estimation.predictor import exp, from_xyzw, quat_xyzw, skew
from vision_grasp.perception.vision_receiver import OFFSETS

from .detector import SIDES
from .phases import Phase

# Relative information, before visibility, arc and fit quality are applied.
GAIN = {Phase.WAIT: 0.5, Phase.FAR: 0.65, Phase.MID: 1.0, Phase.NEAR: 1.15, Phase.CONTACT: 0.25}
SPAN = float(np.linalg.norm(OFFSETS[0] - OFFSETS[1]))
CENTER_STD = 0.00017
NORMAL_STD = np.deg2rad(0.12)


@dataclass(frozen=True)
class Disk:
    center: np.ndarray
    normal: np.ndarray
    quality: float


@dataclass
class Decision:
    packet: dict
    weights: dict = field(default_factory=dict)
    rejected: dict = field(default_factory=dict)
    span_m: float | None = None


def _disk(feature, predicted, axis):
    center = np.asarray(feature["p_m"], dtype=float)
    normal = np.asarray(feature["normal"], dtype=float)
    if center.shape != (3,) or normal.shape != (3,):
        raise ValueError("shape")
    if not np.linalg.norm(center - predicted) <= 0.008:
        raise ValueError("off_prior")
    if not abs(np.linalg.norm(normal) - 1) < 1e-4:
        raise ValueError("normal_length")
    normal = normal / np.linalg.norm(normal)
    if not normal @ axis > np.cos(np.deg2rad(2)):
        raise ValueError("normal_direction")
    quality = float(feature["quality"])
    if not 0.2 <= quality <= 1.0:
        raise ValueError("quality")
    return Disk(center, normal, quality)


def _constraints(features, predicted, axis, decision):
    disks = {}
    for i, side in enumerate(SIDES):
        f = features.get(side)
        if not isinstance(f, dict) or "p_m" not in f:
            decision.rejected[side] = (
                str(f.get("reason", "missing")) if isinstance(f, dict) else "missing"
            )
            continue
        try:
            disks[i] = _disk(f, predicted[i], axis)
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            decision.rejected[side] = str(exc)
    if len(disks) == 2:
        left, right = disks[0], disks[1]
        baseline = left.center - right.center
        decision.span_m = float(np.linalg.norm(baseline))
        if (
            abs(decision.span_m - SPAN) > 0.003
            or abs(baseline @ axis) > 0.003
            or left.normal @ right.normal < np.cos(np.deg2rad(1.0))
        ):
            decision.rejected = dict.fromkeys(SIDES, "inconsistent_pair")
            return {}
    return disks


def _solve(p, R, covariance, disks, phase, decision):
    # Left perturbations in optical axes: d(R r) = -[R r]x dtheta.
    axis = R[:, 0]
    prior = np.linalg.inv(covariance)
    # The large panel constrains tilt much better than a short disk arc.
    prior[3:, 3:] += (np.eye(3) - np.outer(axis, axis)) / np.deg2rad(0.006) ** 2
    info = prior.copy()
    rhs = np.zeros(6)
    H = np.eye(6)
    H[3:, 3:] = -skew(axis)
    for index, disk in disks.items():
        arm = R @ OFFSETS[index]
        H[:3, 3:] = -skew(arm)
        residual = np.concatenate((disk.center - p - arm, disk.normal - axis))
        weight = GAIN[phase] * disk.quality**2
        if len(disks) == 1:
            weight *= 0.4
        decision.weights[SIDES[index]] = weight
        # A circular face supplies no independent roll measurement.
        precision = np.repeat([weight / CENTER_STD**2, weight**2 / NORMAL_STD**2], 3)
        weighted = H.T * precision
        info += weighted @ H
        rhs += weighted @ residual
    joint = np.linalg.inv(info)
    dx = joint @ rhs
    # Shared calibration and ROI errors limit any apparent covariance gain.
    reported = 0.5 * covariance + 0.25 * (joint + joint.T)
    return dict(
        child="target_body",
        p_m=(p + dx[:3]).tolist(),
        q_xyzw=quat_xyzw(exp(dx[3:]) @ R).tolist(),
        cov6=reported.ravel().tolist(),
    )


def fuse(packet: dict, phase: Phase, default_cov: np.ndarray) -> Decision:
    """Keep v1 packets intact on missing features. Let v1 validate the envelope."""
    decision = Decision(packet)
    features = packet.get("disk_features")
    if (
        not packet.get("valid")
        or not isinstance(features, dict)
        or packet.get("frame") != "camera_optical"
    ):
        return decision
    try:
        (body,) = packet["poses"]
        if not isinstance(body, dict) or body.get("child") != "target_body":
            return decision
        p = np.asarray(body["p_m"], dtype=float)
        R = from_xyzw(body["q_xyzw"])
        if p.shape != (3,) or not np.isfinite(p).all():
            return decision
        disks = _constraints(features, p + OFFSETS @ R.T, R[:, 0], decision)
        if not disks:
            return decision
        covariance = np.asarray(body.get("cov6", default_cov), dtype=float).reshape(6, 6)
        if (
            not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, atol=1e-12)
            or np.linalg.eigvalsh(covariance)[0] <= 0
        ):
            return decision
        pose = _solve(p, R, covariance, disks, phase, decision)
        decision.packet = dict(packet, poses=[pose])
    except (KeyError, ValueError, TypeError, OverflowError, np.linalg.LinAlgError):
        # An invalid body measurement must still be rejected by VisionReceiver.
        return Decision(packet, rejected={"body": "malformed"})
    return decision
