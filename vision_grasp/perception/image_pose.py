"""Estimate T_camera_target using only RGB-D and the known rectangular panel.

The reference detector assumes the visible 0.8 x 0.86 m panel is approximately
upright and is the dominant gold plane. It has no access to MjData, segmentation,
dynamics, motion commands, or a previous pose. Reject uncertain observations.
"""
import numpy as np
import mujoco as mj


class Unobserved(ValueError):
    pass


def _plane(rgb, depth, K):
    """Fit the dominant front-facing gold plane using a decimated point cloud."""
    step = 6
    z = depth[::step, ::step]
    r, g, b = rgb[::step, ::step].astype(np.float32).transpose(2, 0, 1)
    keep = ((r-b > 38) & (g-b > 28) & (g > .77*r) & (r > g) &
            (z > .55) & (z < 2.1))
    v, u = np.where(keep)
    if len(u) < 300:
        raise Unobserved('no_gold_panel')
    z = z[v, u]
    points = np.column_stack((((u*step-K[0,2])/K[0,0])*z,
                              ((v*step-K[1,2])/K[1,1])*z, z))
    # Deterministic RANSAC. Reject collinear triples and planes facing away.
    rng = np.random.default_rng(174)
    a, b, c = points[rng.integers(len(points), size=(3, 36))]
    normal = np.cross(b-a, c-a)
    length = np.linalg.norm(normal, axis=1)
    mask = (length > .003) & (np.abs(normal[:,2]) > .72*length)
    if not mask.any():
        raise Unobserved('no_plane')
    normal = normal[mask]/length[mask, None]
    offsets = np.sum(a[mask]*normal, axis=1)
    votes = np.count_nonzero(np.abs(points[::4] @ normal.T - offsets) < .0015, axis=0)
    i = votes.argmax()
    n, h = normal[i], offsets[i]
    for scale in (.0018, .001):
        subset = points[np.abs(points@n-h)<scale]
        if len(subset) < 300:
            raise Unobserved('poor_plane_support')
        center = subset.mean(axis=0)
        diff = subset-center
        n = np.linalg.eigh(diff.T@diff)[1][:, 0]
        if n[2]<0:
            n = -n
        h = center@n
    if n[2] < .72 or h < .25:
        raise Unobserved('plane_tilt')
    return n, h


def _edges(depth, K, n, h):
    """Locate the four relief edges by the 8 mm step from panel to bus."""
    # The small positive depth jump selects far fewer pixels than the full image.
    # Opposite scan directions retain the side of the observed boundary.
    rows = []
    for axis in (0, 1):
        # Keep full resolution across each boundary but decimate *between*
        # parallel scanlines, leaving about 75 observations per exposed side.
        step = 4
        scan = depth[:, ::step] if axis == 0 else depth[::step, :]
        diff = np.diff(scan, axis=axis)
        v, u = np.where((np.abs(diff) > .002) & (np.abs(diff) < .026))
        sign = np.sign(diff[v, u])
        v = v*(step if axis == 1 else 1) + ((1-sign)*.5*(axis == 0)).astype(int)
        u = u*(step if axis == 0 else 1) + ((1-sign)*.5*(axis == 1)).astype(int)
        du = sign*(axis == 1)
        dv = sign*(axis == 0)
        z = depth[v, u]
        z1 = depth[v+dv.astype(int), u+du.astype(int)]
        rays = np.column_stack(((u-K[0,2])/K[0,0], (v-K[1,2])/K[1,1], np.ones(len(u))))
        delta = np.column_stack((du/K[0,0], dv/K[1,1], np.zeros(len(u))))
        ok = (np.abs((rays@n)*z-h)<.001) & (np.abs(((rays+delta)@n)*z1-h-.008)<.0025)
        rays = rays[ok]+.5*delta[ok]
        points = rays*(h/(rays@n))[:, None]
        rows.append((points, sign[ok].astype(int)))
    return rows


def _fit_rect(edges, n):
    """Recover the in-plane angle plus center by robust point-to-line fitting."""
    v0 = np.cross(n, np.array([1., 0., 0.]))
    v0 /= np.linalg.norm(v0)
    uv = np.column_stack((np.cross(v0, n), v0))
    # A horizontal depth transition is primarily a left or right edge.
    # Points on the wrong edge and inside occlusions are rejected by robust loss.
    groups = []
    for pts, side in reversed(edges):
        for s in (-1, 1):
            group = pts[side == s] @ uv
            if len(group) < 8:
                raise Unobserved('partial_contour')
            groups.append(group)
    origin = np.array([.5*(np.median(groups[2*k][:,k])+np.median(groups[2*k+1][:,k]))
                       for k in range(2)])
    phi = 0.
    widths = (-.40, .40, -.43, .43)
    for tol in (.05, .018, .007, .0035, .003):
        R = np.array([[np.cos(phi),-np.sin(phi)], [np.sin(phi),np.cos(phi)]])
        A, errors = [], []
        for i, (g, w) in enumerate(zip(groups, widths)):
            axis = i//2
            xy = g @ R
            b = xy[:, axis]-w
            e = b-origin[axis]
            # Cauchy weighting. Differentiate dot(p, u_phi) and dot(p, v_phi).
            weight = 1/np.sqrt(1+(e/tol)**2)
            col = -xy[:,1] if axis == 0 else xy[:,0]
            jac = np.zeros((len(g),3))
            jac[:,axis] = 1.
            jac[:,2] = col
            A.append(jac*weight[:,None])
            errors.append(weight*e)
        A = np.vstack(A)
        change = np.linalg.solve(A.T@A, A.T@np.concatenate(errors))
        origin += change[:2]
        phi += change[2]
    R = np.array([[np.cos(phi),-np.sin(phi)], [np.sin(phi),np.cos(phi)]])
    for i, (g, w) in enumerate(zip(groups, widths)):
        dist = np.abs((g @ R)[:, i//2] - origin[i//2] - w)
        if np.count_nonzero(dist<.0035) < max(7, .45*len(g)):
            raise Unobserved('inconsistent_edges')
    if abs(phi) > .6:
        raise Unobserved('excess_roll')
    return uv@R, origin


def estimate_pose(frame, target_id='sat1'):
    """Return a vision_interface v1 target_body packet, or a flagged lost frame."""
    m = frame.meta
    out = {k: m[k] for k in ('v', 'clock', 'episode', 'seq', 'capture_ns', 'frame')}
    out.update(target_id=target_id, valid=False, poses=[])
    K = np.asarray(m['K'])
    try:
        n, h = _plane(frame.rgb, frame.depth, K)
        edges = _edges(frame.depth, K, n, h)
        axes, origin = _fit_rect(edges, n)
    except (Unobserved, np.linalg.LinAlgError) as exc:
        out['reason'] = str(exc)
        return out
    # +X of target is inward, +Y left and +Z up in the nominal view.
    R = np.column_stack((n, -axes))
    p = axes@origin + (h+.558)*n
    q = np.empty(4)
    mj.mju_mat2Quat(q, np.ascontiguousarray(R.ravel()))
    out.update(valid=True, confidence=.96, poses=[dict(
        child='target_body', p_m=p.tolist(), q_xyzw=np.roll(q,-1).tolist())])
    return out
