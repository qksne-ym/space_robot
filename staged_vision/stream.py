"""Adapt V2 acquisition to phase-dependent features without changing protocol v1."""

import csv
from collections import Counter, deque
from pathlib import Path

from vision_grasp.estimation.adaptive_filter import AdaptiveFilter
from vision_grasp.perception.pipeline import Stream

from .detector import detect
from .fusion import Decision, fuse
from .phases import Phase


class StagedStream(Stream):
    """Record raw packets for replay. Fuse at the phase known at exposure time."""

    def __init__(self, cfg, model, panel_only=False):
        super().__init__(cfg, model)
        self.panel_only = panel_only
        self.receiver.filter = AdaptiveFilter()
        self.phases = deque(maxlen=int(self.receiver.lag / cfg.sample_s) + 2)
        self.counts = Counter()
        self.writer = None
        if cfg.detail:
            file = self.out.enter_context(
                (Path(cfg.out) / "features.csv").open("w", encoding="utf-8", newline="")
            )
            self.writer = csv.writer(file)
            self.writer.writerow(
                [
                    "seq",
                    "capture_ns",
                    "arrival_s",
                    "phase",
                    "source",
                    "L_gain",
                    "R_gain",
                    "span_m",
                    "L_rejected",
                    "R_rejected",
                    "receiver",
                ]
            )
        if self.mode == "image":
            panel_detector = self.process

            def process(frame):
                t = frame.meta["capture_ns"] * 1e-9
                if any(start <= t < end for start, end in cfg.occlusions):
                    frame.rgb.fill(0)
                    frame.depth.fill(0)
                return panel_detector(frame) if panel_only else detect(frame)

            self.process = process

    def at_capture(self, ns):
        if type(ns) is int:
            for stamp, phase in reversed(self.phases):
                if stamp <= ns:
                    return phase
        return Phase.WAIT

    def _receive(self, packet, t):
        phase = self.at_capture(packet.get("capture_ns"))
        decision = (
            Decision(packet) if self.panel_only else fuse(packet, phase, self.receiver.default_cov)
        )
        accepted = self.receiver.ingest(decision.packet, t)
        if accepted:
            self.latency.append(t - packet["capture_ns"] * 1e-9)
            source = ("body", "single", "pair")[len(decision.weights)]
            if not decision.weights and packet["poses"][0]["child"] != "target_body":
                source = "external"
        else:
            source = "rejected"
        self.counts[(phase, source)] += 1
        if self.writer:
            weights, reasons = decision.weights, decision.rejected
            self.writer.writerow(
                [
                    packet.get("seq"),
                    packet.get("capture_ns"),
                    round(t, 6),
                    phase,
                    source,
                    weights.get("L", 0),
                    weights.get("R", 0),
                    decision.span_m,
                    reasons.get("L"),
                    reasons.get("R"),
                    self.receiver.last_reason,
                ]
            )
        if self.rec:
            try:
                self.rec.write(packet, t)
            except (ValueError, TypeError):
                self.receiver.stats["unrecordable"] += 1

    def update(self, obs):
        t = obs.time
        self.receiver.remember(t, obs.qpos[:3], obs.base_R)
        if self.mode == "image":
            while self.pending and self.pending[0][0] <= t + 1e-9:
                self._receive(self.pending.popleft()[1], t)
        else:
            for packet in self.source.poll(t):
                self._receive(packet, t)
        return self.receiver.predict(t)

    def summary(self):
        counts = {}
        for (phase, source), n in self.counts.items():
            counts.setdefault(phase, {})[source] = n
        return dict(
            super().summary(),
            observations_by_phase=counts,
            detector="panel" if self.panel_only else "staged",
        )
