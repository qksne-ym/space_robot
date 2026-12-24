"""Visual phases derived from estimated disk geometry and the V2 servo gates."""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from vision_grasp.perception.vision_receiver import OFFSETS
from vision_grasp.task.grasp_v2 import GuidedGrasp

FAR_LIMIT = 0.300
STANDOFF = 0.100
AXIAL_TOLERANCE = 0.002


class Phase(StrEnum):
    WAIT = "WAIT"
    FAR = "FAR"
    MID = "MID"
    NEAR = "NEAR"
    CONTACT = "CONTACT"


@dataclass(frozen=True)
class Alignment:
    distance: np.ndarray
    axial: np.ndarray
    lateral: np.ndarray


def geometry(tcp: np.ndarray, p: np.ndarray, R: np.ndarray) -> Alignment:
    """Two signed axial distances and perpendicular errors, in meters."""
    delta = p + OFFSETS @ R.T - tcp
    axis = R[:, 0]
    axial = delta @ axis
    return Alignment(
        np.linalg.norm(delta, axis=1), axial, np.linalg.norm(delta - axial[:, None] * axis, axis=1)
    )


def choose(stage: str, geometry: Alignment | None, reliable: bool) -> Phase:
    """APPROACH and CLOSE are latched by the V2 velocity, pose and dwell gates."""
    if stage in ("CLOSE", "HOLD"):
        return Phase.CONTACT
    if not reliable or geometry is None or stage in ("LOST", "ABORT", "RELEASE", "RETREAT"):
        return Phase.WAIT
    if geometry.distance.max() > FAR_LIMIT:
        return Phase.FAR
    # Allow the same axial tolerance as SYNC, even if pre-grasp is just above 100 mm.
    if stage == "APPROACH" and geometry.axial.max() <= STANDOFF + AXIAL_TOLERANCE:
        return Phase.NEAR
    return Phase.MID


class StagedGrasp(GuidedGrasp):
    """Keep V2 control and require recent confirmed frames throughout sync/closure."""

    def gate(self, pos, axis, v, est):
        safe = super().gate(pos, axis, v, est)
        return safe and est.streak >= 2 and est.age <= self.cfg.stale
