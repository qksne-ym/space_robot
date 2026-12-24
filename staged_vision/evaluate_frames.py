"""Compare panel and fused estimates on exactly the same archived RGB-D views.

Only this offline scorer accesses the archived target poses. The detector sees
a Frame. Phase uses the archived controller stage and estimated TCP distances.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from vision_grasp.config.settings import DISKS, ROOT, SITES
from vision_grasp.estimation.predictor import from_xyzw, log
from vision_grasp.evaluation.metrics import distribution
from vision_grasp.perception.vision_receiver import OFFSETS, VisionReceiver
from vision_grasp.sim.camera import NAME, RGBDCamera, load_model
from vision_grasp.sim.extended import enable_extended

from .detector import SIDES, detect
from .fusion import fuse
from .phases import choose, geometry

ARCHIVE = ROOT / "vision_grasp/results/v2"
TRACKS = ("live", "examples/image_v20", "examples/image_yaw1")


def _pose(packet):
    body = packet["poses"][0]
    return np.array(body["p_m"]), from_xyzw(body["q_xyzw"])


def _score(d, origin, axes, packet, decision):
    """Convert simulator references to optical coordinates after both predictions."""
    target = d.body("target_satellite")
    truth_p = axes.T @ (target.xpos - origin)
    truth_R = axes.T @ target.xmat.reshape(3, 3)
    disks = np.array([d.geom(name).xpos for name in DISKS])
    truth_disks = (disks - origin) @ axes
    errors = {}
    for label, estimate in (("panel", packet), ("staged", decision.packet)):
        p, R = _pose(estimate)
        errors[label + "_body_mm"] = [1e3 * np.linalg.norm(p - truth_p)]
        errors[label + "_angle_deg"] = [np.rad2deg(np.linalg.norm(log(R @ truth_R.T)))]
        errors[label + "_disk_mm"] = (
            1e3 * np.linalg.norm(p + OFFSETS @ R.T - truth_disks, axis=1)
        ).tolist()
    errors["direct_mm"] = []
    errors["direct_normal_deg"] = []
    for i, side in enumerate(SIDES):
        if side in decision.weights:
            feature = packet["disk_features"][side]
            errors["direct_mm"].append(1e3 * np.linalg.norm(feature["p_m"] - truth_disks[i]))
            cosine = np.clip(feature["normal"] @ truth_R[:, 0], -1, 1)
            errors["direct_normal_deg"].append(np.rad2deg(np.arccos(cosine)))
    return errors


def _summary(rows):
    counts = Counter(row["source"] for row in rows)
    metrics = {}
    for name in next((r["errors"] for r in rows if r["errors"]), {}):
        values = [x for row in rows for x in row["errors"].get(name, [])]
        metrics[name] = dict(n=len(values), **distribution(values, 1))
    return dict(frames=len(rows), sources=dict(counts), **metrics)


def evaluate():
    model = enable_extended(load_model())
    d = mj.MjData(model)
    camera = model.camera(NAME).id
    covariance = VisionReceiver().default_cov
    rows = []
    with RGBDCamera(model) as renderer:
        for track in TRACKS:
            with np.load(ARCHIVE / track / "trajectory.npz") as data:
                ts, states, stages = data["t"], data["qpos"], data["stage"]
            if not np.allclose(np.diff(ts), 0.005):
                raise ValueError("Expected 200 Hz archived trajectory")
            # Exclude the terminal sample as in the live control loop.
            for i in range(0, len(ts) - 1, 10):
                d.time, d.qpos[:] = ts[i], states[i]
                mj.mj_forward(model, d)
                packet = detect(renderer.capture(d, i))
                if not packet["valid"]:
                    rows.append(dict(track=track, phase="WAIT", source="invalid", errors={}))
                    continue
                origin = d.cam_xpos[camera]
                axes = d.cam_xmat[camera].reshape(3, 3) @ np.diag([1, -1, -1])
                tcp = (np.array([d.site(name).xpos for name in SITES]) - origin) @ axes
                phase = choose(stages[i], geometry(tcp, *_pose(packet)), True)
                decision = fuse(packet, phase, covariance)
                errors = _score(d, origin, axes, packet, decision)
                source = ("body", "single", "pair")[len(decision.weights)]
                rows.append(dict(track=track, phase=phase, source=source, errors=errors))
    return dict(
        overall=_summary(rows),
        **{
            key: {
                v: _summary([r for r in rows if r[key] == v])
                for v in sorted({r[key] for r in rows})
            }
            for key in ("track", "phase")
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = evaluate()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["overall"], indent=2))
