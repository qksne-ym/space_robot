"""Matched closed-loop RGB-D trials, with and without direct disk observations."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from vision_grasp.config.settings import Config
from vision_grasp.evaluation.campaign import cases

from .run import run

MOTIONS = {**cases(), **cases(True)}
POSITIVES = (
    "static",
    "translation",
    "v10",
    "v20",
    "rotation",
    "yaw1",
    "combined",
    "frequency10",
    "latency150",
    "blackout",
)
LIMITS = ("yaw3", "blind")
SCENARIOS = POSITIVES + LIMITS


def scenario(name: str) -> Config:
    """A blackout replaces both RGB and depth with zero at exposure time."""
    if name == "blackout":
        cfg = Config(occlusions=((10.0, 10.35),))
    elif name == "blind":
        cfg = Config(occlusions=((0.0, 1.0),), timeout=1.0)
    else:
        cfg = MOTIONS[name]
    return replace(cfg, mode="image", extended=True, detail=True, frame="camera_optical")


def compare(out: Path, names=SCENARIOS):
    rows = []
    for name in names:
        for panel in (True, False):
            variant = "panel" if panel else "staged"
            directory = out / name / variant
            directory.mkdir(parents=True, exist_ok=False)
            result = run(replace(scenario(name), out=str(directory)), panel_only=panel)
            row = {
                k: result[k]
                for k in (
                    "success",
                    "failure",
                    "pose_error_mm",
                    "pose_error_deg",
                    "six_pad_s",
                    "max_slip_mm",
                    "peak_normal_N",
                    "early_contact",
                    "unexpected_contacts",
                    "max_approach_radial_mm",
                    "observations_by_phase",
                )
            }
            rows.append(dict(case=name, variant=variant, **row))
            print(name, variant, result["success"], result["failure"], flush=True)
    (out / "comparison.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cases", choices=SCENARIOS, nargs="+", default=SCENARIOS)
    args = cli.parse_args()
    compare(args.out, args.cases)
