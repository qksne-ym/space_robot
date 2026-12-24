"""Static MuJoCo geometry queries only, no dynamics or robot commands."""
from pathlib import Path
from math import asin, cos, sin
import numpy as np
import mujoco as mj

root = Path(__file__).resolve().parents[1]
m = mj.MjModel.from_xml_path(str(root / 'space-robot/satellite_dual_arm.xml'))
d = mj.MjData(m)
mj.mj_forward(m, d)
disk = 'target_left_capture_disk'
site = 'left_grasp_center'
pads = ['left_finger%d_pad' % i for i in (1, 2, 3)]
disk_id = m.geom(disk).id
pad_ids = [m.geom(p).id for p in pads]
R = m.geom(disk).size[0]
p = m.geom(pads[0]).size[0]
L = m.geom(pads[0]).pos[2]
r = m.body('left_finger1_root').pos[0]
slot = m.body('left_finger1_root').pos[2] + m.body('left_finger1_tip').pos[2] - m.site(site).pos[2]
angle = asin((r-R-p)/L)
offset = slot + L*cos(angle)
print('MuJoCo', mj.__version__, 'cameras', m.ncam, 'sensors', m.nsensor)
print('open radial clearance mm', (r-R-p)*1e3)
print('nominal side tangency radians', round(angle,7), 'pad axial offset mm', round(offset*1000,4))
# Place one target disk coaxially in an isolated kinematic query. Only count the
# three selected pad-disk pairs. Other bodies and contacts are irrelevant here.
G = d.site(site).xmat.reshape(3,3).copy()
D = d.geom(disk).xmat.reshape(3,3).copy()
T = G @ D.T @ d.body('target_satellite').xmat.reshape(3,3)
q = np.empty(4)
mj.mju_mat2Quat(q, np.ascontiguousarray(T.ravel()))
center = d.site(site).xpos.copy()
print('disk_minus_site_mm, finger_angle_rad, pad_plane_minus_disk_mm, contacting_pad_count')
for dz in [0., offset, .100]:
    d.joint('target_free').qpos[:] = np.r_[center+dz*G[:,2]-T@m.geom(disk).pos,q]
    for theta in (0., .250, .256, .257, .260, .300):
        for i in (1,2,3):
            d.joint('left_finger%d_bend' % i).qpos[0] = theta
        mj.mj_forward(m, d)
        contacts = {int(j) for pair in d.contact.geom if disk_id in pair for j in pair if int(j) in pad_ids}
        measured = G[:,2]@(d.geom(pads[0]).xpos-d.geom(disk).xpos)
        print(f'{1000*dz:.4f}, {theta:.3f}, {measured*1000:.4f}, {len(contacts)}')
