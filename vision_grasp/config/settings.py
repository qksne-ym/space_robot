"""SI inside the controller. CLI converts human-readable units once."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / 'space-robot/satellite_dual_arm.xml'
DEPTH = .0275534
SIDES = ('left', 'right')
PADS = [f'{s}_finger{i}_pad' for s in SIDES for i in range(1, 4)]
FINGERS = [f'{s}_finger{i}_bend' for s in SIDES for i in range(1, 4)]
DISKS = [f'target_{s}_capture_disk' for s in SIDES]
SITES = [s+'_grasp_center' for s in SIDES]


@dataclass
class Config:
    mode: str = 'mock'
    episode: str = 'sim01'
    seed: int = 7
    velocity: tuple = (0., .005, .001)
    rotation: tuple = (.003, .001, .006)
    offset: tuple = (0., 0., 0.)
    hz: float = 20.
    delay: float = .05
    jitter: float = 0.
    drop: float = 0.
    occlusions: tuple = ()
    pos_std: float = .0003
    rot_std: float = .0005235988
    kind: str = 'body'
    frame: str = 'base'
    timeout: float = 42.
    hold: float = 5.
    push: float = 2.
    endpoint: str = 'tcp://127.0.0.1:5559'
    publish: str = ''
    replay: str = ''
    realtime: bool = False
    viewer: bool = False
    depth: float = DEPTH
    substeps: int = 1
    task: str = 'grasp'
    detail: bool = True
    out: str = 'vision_grasp/results/latest'
    max_attempts: int = 2
    min_force: float = .45
    nominal_force: float = 4.0
    max_force: float = 16.
    sample_s: float = .005
    calibration: str = ''
    extended: bool = False

    @property
    def stale(self):
        return max(.10, self.delay + 2.1/self.hz + 3*self.jitter)

    def verify(self):
        if not 0 < self.hz <= 1/self.sample_s or self.substeps not in (1,2,5):
            raise ValueError('Check camera Hz and physics substeps')
        if min(self.delay, self.jitter, self.pos_std, self.rot_std) < 0 or not 0 <= self.drop <= 1:
            raise ValueError('Invalid noise model')
        if not .015 <= self.depth <= .045 or self.hold <= 0 or self.timeout <= 0:
            raise ValueError('Invalid capture depth or duration')
