"""Base-mounted RGB-D camera. This module owns a renderer, never a controller."""
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

P_BC = np.array([.92, 0., 0.])
# The columns are right, down, forward of the optical frame, expressed in B.
R_BC = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
NAME = 'servicer_front'
WIDTH, HEIGHT, FOVY = 640, 480, 60.
DEFAULT_SCENE = Path(__file__).resolve().parents[2] / 'space-robot/satellite_dual_arm.xml'


@dataclass(frozen=True)
class Frame:
    meta: dict
    rgb: np.ndarray
    depth: np.ndarray


def add_camera(spec):
    """Add a massless fixed camera before compiling any additional scene edits."""
    spec.body('satellite').add_camera(name=NAME, pos=P_BC,
                                    xyaxes=np.r_[R_BC[:, 0], -R_BC[:, 1]],
                                    fovy=FOVY, resolution=[WIDTH, HEIGHT], ipd=0)
    return spec


def load_model(path=DEFAULT_SCENE):
    return add_camera(mj.MjSpec.from_file(str(path))).compile()


def _context():
    backend = os.getenv('MUJOCO_GL', '').lower()
    if backend == 'egl' or (not backend and sys.platform == 'linux' and not os.getenv('DISPLAY')):
        # Some GPU containers mount only NVIDIA's vendor library. Use the local
        # GLVND dispatcher if the system has none; never change system packages.
        gl = Path(__file__).with_name('gl')
        try:
            ctypes.CDLL('libEGL.so.1')
        except OSError:
            ctypes.CDLL(str(gl / 'usr/lib/x86_64-linux-gnu/libEGL.so.1'),
                        mode=ctypes.RTLD_GLOBAL)
            os.environ.setdefault('__EGL_VENDOR_LIBRARY_FILENAMES', str(gl / 'nvidia.json'))
        from mujoco.egl import GLContext
    else:
        from mujoco import GLContext
    return GLContext(WIDTH, HEIGHT)


class RGBDCamera:
    """Call capture only after mj_forward/mj_step1, on the renderer owner thread."""
    def __init__(self, model):
        self.model = model
        cam = model.camera(NAME)
        self.camera = mj.MjvCamera()
        self.camera.type = mj.mjtCamera.mjCAMERA_FIXED
        self.camera.fixedcamid = cam.id
        self.scene = mj.MjvScene(model, maxgeom=2000)
        self.option = mj.MjvOption()
        self.option.sitegroup[:] = 0
        self.rect = mj.MjrRect(0, 0, WIDTH, HEIGHT)
        self.gl = _context()
        self.gl.make_current()
        # Avoid the device-dependent subpixel depth sample selected by MSAA.
        samples = model.vis.quality.offsamples
        try:
            model.vis.quality.offsamples = 0
            self.ctx = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_100.value)
        finally:
            model.vis.quality.offsamples = samples
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.ctx)
        self.ctx.readDepthMap = mj.mjtDepthMap.mjDEPTH_ZEROFAR
        self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
        f = float(.5*HEIGHT/np.tan(np.deg2rad(cam.fovy[0]/2)))
        self.intrinsics = [[f, 0., (WIDTH-1)/2], [0., f, (HEIGHT-1)/2], [0., 0., 1.]]

    def capture(self, d, seq, episode='sim01'):
        self.gl.make_current()
        mj.mjv_updateScene(self.model, d, self.option, None, self.camera,
                           mj.mjtCatBit.mjCAT_ALL.value, self.scene)
        mj.mjr_render(self.rect, self.scene, self.ctx)
        rgb = np.empty((HEIGHT, WIDTH, 3), np.uint8)
        z = np.empty((HEIGHT, WIDTH), np.float32)
        mj.mjr_readPixels(rgb, z, self.rect, self.ctx)
        # Invert reversed perspective Z (0 at far). Background is coded as zero.
        near = self.model.vis.map.znear*self.model.stat.extent
        far = self.model.vis.map.zfar*self.model.stat.extent
        depth = near / (z * (1 - near/far) + near/far)
        depth[z <= 0] = 0.
        meta = dict(v=1, episode=episode, clock='sim', capture_ns=round(d.time*1e9),
                    seq=int(seq), frame='camera_optical', width=WIDTH, height=HEIGHT,
                    K=self.intrinsics, distortion=[], p_BC=P_BC.tolist(), R_BC=R_BC.tolist(),
                    color='rgb8', depth='f32le_z_m')
        return Frame(meta, np.ascontiguousarray(rgb[::-1]), np.ascontiguousarray(depth[::-1], '<f4'))

    def close(self):
        if self.gl is not None:
            self.gl.make_current()
            self.ctx.free()
            self.gl.free()
            self.ctx = self.gl = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
