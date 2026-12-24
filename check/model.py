"""Export the compiled servicer tree, then compare mnplt with MuJoCo."""
import ctypes as ct
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'space-robot/satellite_dual_arm.xml'
SIDES = ('left', 'right')
ARMS = [f'{s}_joint{i}' for s in SIDES for i in range(1, 8)]
SITES = [s+'_grasp_center' for s in SIDES]


def home(m):
    d = mj.MjData(m)
    for s, sign in zip(SIDES, (1, -1)):
        for i, value in [(1, .2*sign), (2, .2*sign), (4, 1.57)]:
            name = f'{s}_joint{i}'
            d.joint(name).qpos[0] = d.actuator(name).ctrl[0] = value
    mj.mj_forward(m, d)
    return d


def vector(x):
    return ' '.join(format(v, '.17g') for v in x)


def rpy(R):
    a = np.hypot(R[0, 0], R[1, 0])
    pitch = np.arctan2(-R[2, 0], a)
    if a < 1e-10:
        return [0., pitch, np.arctan2(-R[0, 1], R[1, 1])]
    return [np.arctan2(R[2, 1], R[2, 2]), pitch, np.arctan2(R[1, 0], R[0, 0])]


def export(m, path):
    # Build a rigid-body tree in the zero configuration. Merge all fixed
    # descendants with their nearest moving parent using the parallel axis rule.
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    root = m.body('satellite').id
    bodies = np.flatnonzero(m.body_rootid == root)
    tree = ET.Element('robot', name='servicer_for_mnplt')
    com = {}
    R = d.xmat.reshape(-1, 3, 3)
    RI = d.ximat.reshape(-1, 3, 3)
    for b in np.unique(m.body_weldid[bodies]):
        ids = bodies[m.body_weldid[bodies] == b]
        mass = m.body_mass[ids].sum()
        center = np.average(d.xipos[ids], axis=0, weights=m.body_mass[ids])
        inertia = np.zeros((3, 3))
        for i in ids:
            dx = d.xipos[i] - center
            inertia += RI[i] @ np.diag(m.body_inertia[i]) @ RI[i].T
            inertia += m.body_mass[i] * (dx.dot(dx)*np.eye(3) - np.outer(dx, dx))
        I = R[b].T @ inertia @ R[b]
        com[b] = R[b].T @ (center - d.xpos[b])
        link = ET.SubElement(tree, 'link', name=m.body(b).name)
        inertial = ET.SubElement(link, 'inertial')
        ET.SubElement(inertial, 'origin', xyz=vector(com[b]), rpy='0 0 0')
        ET.SubElement(inertial, 'mass', value=str(mass))
        ET.SubElement(inertial, 'inertia', **{
            'i'+'xyz'[i]+'xyz'[j]: str(I[i, j]) for i in range(3) for j in range(i, 3)})
        if b == root:
            continue
        parent = m.body_weldid[m.body_parentid[b]]
        j = m.body_jntadr[b]
        if (m.body_jntnum[b] != 1 or m.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE
                or np.linalg.norm(m.jnt_pos[j]) > 1e-12 or m.qpos0[m.jnt_qposadr[j]] != 0):
            raise ValueError('This exporter expects one zero-offset hinge per moving body')
        joint = ET.SubElement(tree, 'joint', name=m.joint(j).name, type='continuous')
        ET.SubElement(joint, 'parent', link=m.body(parent).name)
        ET.SubElement(joint, 'child', link=m.body(b).name)
        ET.SubElement(joint, 'origin', xyz=vector(R[parent].T @ (d.xpos[b] - d.xpos[parent])),
                      rpy=vector(rpy(R[parent].T @ R[b])))
        ET.SubElement(joint, 'axis', xyz=vector(m.jnt_axis[j]))
    # Internal URDF holds only kinematics and inertia. Limits, motors, scene
    # contacts and integration stay in the original MJCF.
    ET.indent(tree)
    ET.ElementTree(tree).write(path, encoding='utf-8', xml_declaration=True)
    offsets = []
    for s in SITES:
        b = m.body_weldid[m.site_bodyid[m.site(s).id]]
        offsets.append(R[b].T @ (d.site(s).xpos - d.xpos[b]) - com[b])
    return np.array(offsets)


class Bridge:
    def __init__(self, m):
        self.m = m
        path = ROOT / 'build/servicer.urdf'
        self.offsets = export(m, path)
        lib = self.lib = ct.CDLL(str(ROOT / 'build/libmnplt_check.so'))
        lib.open_model.argtypes = [ct.c_char_p]
        lib.open_model.restype = ct.c_void_p
        lib.close_model.argtypes = [ct.c_void_p]
        lib.close_model.restype = None
        lib.joint_name.argtypes = [ct.c_void_p, ct.c_int]
        lib.joint_name.restype = ct.c_char_p
        lib.evaluate.argtypes = [ct.c_void_p] + [np.ctypeslib.ndpointer(
            dtype=np.float64, flags='C_CONTIGUOUS')]*7
        lib.evaluate.restype = ct.c_int
        self.ctx = lib.open_model(bytes(path))
        if not self.ctx:
            raise ValueError('Cannot load service robot in mnplt')
        self.names = [lib.joint_name(self.ctx, i).decode() for i in range(20)]
        joints = [m.joint(n).id for n in self.names]
        base = m.joint('base_free').id
        self.iq = np.r_[m.jnt_qposadr[base]+np.arange(7), m.jnt_qposadr[joints]]
        self.iv = np.r_[m.jnt_dofadr[base]+np.arange(6), m.jnt_dofadr[joints]]
        self.arm_cols = np.array([6+self.names.index(n) for n in ARMS])
        self.rotors = np.diag(m.dof_armature[self.iv])

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.lib.close_model(self.ctx)
        self.ctx = None

    def compute(self, d):
        if not self.ctx:
            raise RuntimeError('Closed bridge')
        xyz, J, H, c = np.empty((2, 3)), np.empty((12, 26)), np.empty((26, 26)), np.empty(26)
        if self.lib.evaluate(self.ctx, d.qpos[self.iq], d.qvel[self.iv], self.offsets, xyz, J, H, c):
            raise ValueError('C++ computation failed')
        return xyz, J, H + self.rotors, c


def check():
    m = mj.MjModel.from_xml_path(str(PATH))
    print('MuJoCo', mj.__version__, 'nq, nv, nu:', m.nq, m.nv, m.nu, 'dt', m.opt.timestep)
    print('satellite body mass, servicer total mass', m.body('satellite').mass, m.body('satellite').subtreemass)
    print('arm actuators', [m.actuator(n).id for n in ARMS])
    rng = np.random.default_rng(445)
    d = home(m)
    errs = []
    with Bridge(m) as bridge:
        print('mnplt joint order:', bridge.names)
        jids = [m.joint(n).id for n in bridge.names]
        qmin, qmax = m.jnt_range[jids].T
        for sample in range(101):
            if sample:
                d.qpos[bridge.iq[:3]] = rng.uniform(-1, 1, 3)
                quat = rng.normal(size=4)
                d.qpos[bridge.iq[3:7]] = quat / np.linalg.norm(quat)
                d.qpos[bridge.iq[7:]] = rng.uniform(qmin, qmax)
                d.qvel[bridge.iv] = rng.uniform(-.4, .4, 26)
            mj.mj_forward(m, d)
            x, J, H, c = bridge.compute(d)
            actual = np.array([d.site(n).xpos for n in SITES])
            Jmj = np.zeros((12, m.nv))
            for i, n in enumerate(SITES):
                mj.mj_jacSite(m, d, Jmj[6*i:6*i+3], Jmj[6*i+3:6*i+6], m.site(n).id)
            M = np.empty((m.nv, m.nv))
            mj.mj_fullM(m, d, M)
            M = M[np.ix_(bridge.iv, bridge.iv)]
            errors = [np.max(np.abs(x-actual)), np.max(np.abs(J-Jmj[:, bridge.iv])),
                      np.max(np.abs(H-M)), np.linalg.norm(H-M)/np.linalg.norm(M),
                      np.max(np.abs(c-d.qfrc_bias[bridge.iv]))]
            errs.append(errors)
        print('max across home and 100 random states')
        peak = np.max(errs, axis=0)
        for label, value in zip(['site_xyz_m','jac_abs','mass_abs','mass_rel_F','bias_abs'], peak):
            print(f'{label}: {value:.9g}')
        if not np.all(peak < [1e-10, 1e-10, 1e-4, 1e-7, 1e-5]):
            raise ValueError('Numerical comparison exceeded bounds')


if __name__ == '__main__':
    check()
