"""Run the original main.py with the display and wall-clock sleep stubbed."""
import runpy
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch
import mujoco.viewer
import numpy as np
from model import PATH


class Headless:
    def __init__(self, model, data):
        self.data = data
        self.cam = SimpleNamespace(lookat=np.zeros(3))
        self.steps = 0
        self.contacts = 0

    def lock(self):
        return nullcontext()

    def is_running(self):
        self.contacts += int(self.data.ncon != 0)
        self.steps += 1
        return self.steps <= 3000

    def sync(self):
        pass


def run(flags):
    seen = []
    def fake_viewer(m, d):
        view = Headless(m, d)
        seen.append(view)
        return nullcontext(view)
    app = str(PATH.with_name('main.py'))
    with patch('mujoco.viewer.launch_passive', fake_viewer), patch('time.sleep'), \
         patch.object(sys, 'argv', [app, *flags]):
        runpy.run_path(app, run_name='__main__')
    v, = seen
    d = v.data
    print(flags or ['default'], 'time', round(d.time, 4), 'contacts in steps', v.contacts,
          'warnings', d.warning.number, 'left_joint2', d.joint('left_joint2').qpos)
    assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
    assert np.isclose(d.time, 15.) and not d.warning.number.any()


for flags in ([], ['--demo'], ['--folded'], ['--demo', '--folded']):
    run(flags)
