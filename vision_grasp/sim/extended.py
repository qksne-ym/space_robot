"""Compile a stricter collision scene, independently of the source XML.

The base scene disables collisions on several links. MuJoCo does not put
these into its compiled collision trees. Patching geom masks on MjModel
alone would leave some enabled contacts undetectable.
"""
from pathlib import Path

import mujoco as mj
import numpy as np

SCENE = Path(__file__).resolve().parents[2] / "space-robot/satellite_dual_arm.xml"


def enable_extended(model=None):
    """Return a new MjModel with extra inter-vehicle contacts enabled.

    Accept the stock scene, its camera variant or a custom uncompiled MjSpec.
    Call this *before* making MjData and before tuning physics parameters.
    If given a model, the original XML is recompiled, retaining the time step.
    Pass an MjSpec for any customizations beyond the optional service camera.
    """
    if isinstance(model, mj.MjSpec):
        spec = model.copy()
    else:
        spec = mj.MjSpec.from_file(str(SCENE))
        if model is not None and model.ncam:
            from vision_grasp.sim.camera import NAME, add_camera
            if model.ncam != 1 or model.camera(0).name != NAME:
                raise ValueError("Provide the customized MjSpec for this camera")
            add_camera(spec)
    # Bit 1 is the stock scene filter. Bit 2 is emitted only by the
    # servicer and accepted only on the target, including visual covers.
    # This does not enable gripper parts rubbing on their own supports.
    for geom in spec.geoms:
        name = geom.parent.name
        if name.startswith("target_"):
            geom.conaffinity |= 2
        elif name == "satellite" or name.startswith(("left_", "right_")):
            geom.contype |= 2
    extended = spec.compile()
    if isinstance(model, mj.MjModel):
        if (model.ngeom != extended.ngeom or model.nbody != extended.nbody
                or model.nq != extended.nq or model.nu != extended.nu
                or not np.allclose(model.body_mass, extended.body_mass)
                or not np.allclose(model.body_inertia, extended.body_inertia)):
            raise ValueError("Only stock MjModel variants are supported. Pass your MjSpec instead.")
        extended.opt.timestep = model.opt.timestep
    return extended
