"""Staged dual-arm capture from the base RGB-D camera."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from vision_grasp.perception.image_stream import IMAGE_ENDPOINT, POSE_ENDPOINT

from .benchmark import SCENARIOS, scenario
from .live import publisher
from .run import run


def parse_args(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("image", "live", "zmq", "replay"), default="image")
    cli.add_argument("--case", choices=SCENARIOS, default="combined")
    cli.add_argument("--velocity", nargs=3, type=float, help="initial X Y Z velocity in mm/s")
    cli.add_argument("--omega", nargs=3, type=float, help="initial X Y Z rates in deg/s")
    cli.add_argument("--panel-only", action="store_true", help="disable direct disk observations")
    cli.add_argument("--replay", type=Path, help="raw observations.jsonl from a previous run")
    cli.add_argument("--images", default=IMAGE_ENDPOINT, help="RGB-D PUB endpoint")
    cli.add_argument("--endpoint", default=POSE_ENDPOINT, help="pose PUB endpoint")
    cli.add_argument(
        "--out", type=Path, help="new or empty directory, default ~/staged_vision_runs/run-*"
    )
    args = cli.parse_args(argv)
    cfg = scenario(args.case)
    if args.velocity:
        cfg.velocity = tuple(np.array(args.velocity) / 1000)
    if args.omega:
        cfg.rotation = tuple(np.deg2rad(args.omega))
    if (args.mode == "replay") != bool(args.replay):
        cli.error("use --mode replay together with --replay FILE")
    if args.mode == "replay":
        if not args.replay.is_file():
            cli.error("missing replay file")
        cfg.replay = str(args.replay.resolve())
        cfg.occlusions = ()  # Outages are already represented in the packets.
    elif cfg.occlusions and args.mode != "image":
        cli.error("blackout and blind require --mode image")
    cfg.mode = "zmq" if args.mode == "live" else args.mode
    if cfg.mode == "zmq":
        cfg.publish, cfg.endpoint, cfg.realtime = args.images, args.endpoint, True
    if args.out:
        out = args.out.expanduser().resolve()
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            cli.error("--out must be new or empty")
        out.mkdir(parents=True, exist_ok=True)
    else:
        root = Path.home() / "staged_vision_runs"
        root.mkdir(exist_ok=True)
        out = Path(mkdtemp(prefix="run-", dir=root))
    cfg.out = str(out)
    return args, cfg


def main():
    args, cfg = parse_args()
    worker = (
        publisher(cfg.publish, cfg.endpoint, args.panel_only)
        if args.mode == "live"
        else nullcontext()
    )
    with worker:
        result = run(cfg, panel_only=args.panel_only, verbose=True)
    keys = (
        "success",
        "failure",
        "sim_s",
        "wall_s",
        "six_pad_s",
        "max_slip_mm",
        "peak_normal_N",
        "early_contact",
        "receiver",
        "observations_by_phase",
        "realtime_miss_ticks",
    )
    print(json.dumps({key: result[key] for key in keys}, indent=2))
    print(Path(cfg.out) / "summary.json")
    return 0 if result["success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
