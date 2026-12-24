"""Velocity dampers for two arms, using an independent geometric planning model.

The public entry point accepts a *servicer-only* configuration and the output of
the target estimator. It cannot read target simulation state or contact IDs.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import mujoco as mj
import numpy as np


@dataclass(frozen=True)
class CollisionResult:
    A: np.ndarray
    b: np.ndarray
    distance: float
    pair: str
    collision: bool
    safe: bool
    # Each active constraint has its own pair, distance and minimum clearance.
    names: tuple[str, ...]
    gaps: np.ndarray
    margins: np.ndarray


class CollisionGuard:
    """Estimate clearance and form A @ qdot >= b. One instance per worker.

    qdot is the 14-vector [left 1..7, right 1..7]. Velocities use m/s and
    rad/s. The returned minimum distance is saturated at the query radius.
    """
    def __init__(self, model, *, influence=.060, gain=6.0):
        if not np.isfinite([influence, gain]).all() or influence <= 0 or gain <= 0:
            raise ValueError("influence and gain must be positive")
        self.influence, self.gain = influence, gain
        m = self._m = copy.copy(model)
        if m.joint("base_free").qposadr[0] != 0 or m.joint("target_free").qposadr[0] != 27:
            raise ValueError("Expected a 27-coordinate servicer followed by target_free")
        self._d = mj.MjData(m)
        self._arm = np.array([m.joint(f"{side}_joint{j}").dofadr[0]
                              for side in ("left", "right") for j in range(1, 8)])
        self._finger = np.array([m.joint(f"{side}_finger{j}_bend").dofadr[0]
                                 for side in ("left", "right") for j in range(1, 4)])
        self._qi = np.array([m.joint(f"{side}_joint{j}").qposadr[0]
                             for side in ("left", "right") for j in range(1, 8)])
        self._tv = int(m.joint("target_free").dofadr[0])
        self._known = np.zeros(m.nv)

        # Replace one disabled visual panel in the *private* model with a box
        # covering both swept wing volumes. All hinge axes are parallel to X.
        # The total distance from the root hinge to any tip is < 2.0 m.
        # No ground-truth solar joint coordinates need to be supplied.
        wing = m.geom("target_panel_plus_1_cells").id
        m.geom_pos[wing] = (0, -.65, 0)
        m.geom_size[wing] = (.322, 2.66, 2.01)
        m.geom_aabb[wing, :3] = 0.
        m.geom_aabb[wing, 3:] = m.geom_size[wing]
        m.geom_rbound[wing] = np.linalg.norm(m.geom_size[wing])
        self._wing = wing
        self._labels = [m.geom(i).name or f"{m.body(m.geom_bodyid[i]).name}#{i}"
                        for i in range(m.ngeom)]
        self._labels[wing] = "target_wing_sweep"
        self._prepare_pairs()

    def _prepare_pairs(self):
        m = self._m
        bodies = m.geom_bodyid
        root = m.body_rootid[bodies]
        service = np.flatnonzero(root == m.body("satellite").id)
        target = np.flatnonzero(root == m.body("target_satellite").id)
        weld = m.body_weldid[bodies]
        parent = m.body_weldid[m.body_parentid[weld]]
        disks = {m.geom("target_"+s+"_capture_disk").id: s for s in ("left", "right")}
        pairs = []
        for i in service:
            # Rigidly connected and directly hinged pieces share material by
            # construction at the joint. Keep all other pairs including both
            # arms against the satellite bus, its wings, and each other.
            for j in service[service > i]:
                if weld[i] == weld[j] or weld[i] == parent[j] or weld[j] == parent[i]:
                    continue
                pairs.append((i, j, False, False))
            for j in target:
                body = m.body(bodies[i]).name
                matching = j in disks and body.startswith(disks[j]+"_finger") and body.endswith("_tip")
                pad = matching and self._labels[i].endswith("_pad")
                pairs.append((i, j, pad, matching and not pad))
        self._i, self._j, self._pad, self._tip = map(np.array, zip(*pairs))
        self._wrist = np.array([
            m.body(bodies[i]).name.endswith("_link5") and
            m.body(bodies[j]).name == m.body(bodies[i]).name[:-5] + "gripper" and
            self._labels[j].endswith(("_palm", "_wrist_adapter"))
            for i, j, _, _ in pairs])
        self._cap = np.full((2, len(pairs)), np.inf)
        # The target's vision uncertainty must not inflate distances between
        # parts of the calibrated servicer. The two wrist clearances reflect
        # the nominal design at large wrist pitch.
        self._cap[:, root[self._j] == m.body("satellite").id] = .006
        wrist_links = np.array([
            m.body(bodies[i]).name.endswith("_link5") and
            m.body(bodies[j]).name == m.body(bodies[i]).name[:-1] + "7"
            for i, j, _, _ in pairs])
        self._cap[:, wrist_links] = .003
        self._cap[:, self._wrist] = .002
        # The 14 mm pad sticks out only ~3 mm past the 11 mm support.
        # During closure still guard the shank, including the last millimeter.
        self._cap[1, self._tip] = .001
        self._names = tuple(f"{self._labels[i]} / {self._labels[j]}" for i, j, _, _ in pairs)

    def _near_pairs(self, radius):
        # A world-axis AABB is an outer bound even for MuJoCo visual-only
        # geoms. Keep the mesh AABB's nonzero local center in the transform.
        box = self._m.geom_aabb
        R = self._d.geom_xmat.reshape(-1, 3, 3)
        c = self._d.geom_xpos + np.einsum('ijk,ik->ij', R, box[:, :3])
        e = np.einsum('ijk,ik->ij', np.abs(R), box[:, 3:])
        lo, hi = (c-e).T.copy(), (c+e+radius).T.copy()
        i, j = self._i, self._j
        # Cull along the nominal boom axis first and only gather survivors
        # on the two transverse axes.
        active = np.flatnonzero((lo[0][i] <= hi[0][j]) & (lo[0][j] <= hi[0][i]))
        for k in (1, 2):
            a, b = i[active], j[active]
            active = active[(lo[k][a] <= hi[k][b]) & (lo[k][b] <= hi[k][a])]
        return active

    def _load(self, qpos27, p, R, margin):
        if not np.isfinite(margin) or margin < 0:
            raise ValueError("Invalid margin")
        state = self._d.qpos
        state[:27] = qpos27
        state[27:30] = p
        R = np.asarray(R, dtype=float).reshape(3, 3)
        if not np.isfinite(state[:30]).all() or not np.isfinite(R).all():
            raise ValueError("Non-finite observation")
        if abs(state[3:7] @ state[3:7] - 1) > 1.e-4:
            raise ValueError("Invalid base orientation")
        if abs(np.linalg.det(R) - 1) > 1.e-4 or np.max(np.abs(R.T @ R - np.eye(3))) > 1.e-4:
            raise ValueError("Invalid estimated target orientation")
        mj.mju_mat2Quat(state[30:34], np.ascontiguousarray(R.ravel()))
        return R

    def _clear(self, allow_pads, margin):
        m, d = self._m, self._d
        mj.mj_fwdKinematics(m, d)
        ks = self._near_pairs(margin + 1.e-7)
        if allow_pads:
            ks = ks[~self._pad[ks]]
        limits = np.minimum(self._cap[int(allow_pads), ks], margin)
        for i, j, limit in zip(self._i[ks], self._j[ks], limits):
            dist = mj.mj_geomDistance(m, d, i, j, limit+1.e-7, None)
            if not (dist > 0 and dist >= limit):
                return False
        return True

    def clear(self, qpos27, p, R, *, allow_pads=False, margin=.006):
        """Fast Boolean feasibility test without Jacobians."""
        self._load(qpos27, p, R, margin)
        return self._clear(allow_pads, margin)

    def path_clear(self, qpos27, path, t0, duration, p, R, v, omega, *,
                   margin=.006, samples=10, B=None):
        """Screen candidate intercepts. This is discrete, not a swept proof.

        Use a constant target twist and optionally the local momentum map
        B = H_bb^(-1) H_b,arms, frozen at the expansion point. Re-evaluate
        constraints on measured states while following the selected path.
        """
        if not np.isfinite([t0, duration]).all() or duration <= 0 or samples < 2:
            raise ValueError("Invalid preview interval")
        R = self._load(qpos27, p, R, margin)
        v, omega = np.asarray(v, float), np.asarray(omega, float)
        if not np.isfinite([v, omega]).all():
            raise ValueError("Invalid estimated twist")
        w_body = R.T @ omega
        q = self._d.qpos
        start = q.copy()
        arm_start = start[self._qi]
        # For the default wrist sweep the outer finger passes close to the
        # target around 73% of the nominal transit. Keep this sample even
        # when the rest of the candidate grid is coarse.
        grid = np.unique(np.r_[np.linspace(0., 1., samples), .73])
        for u in grid:
            dt = float(duration*u)
            arm = path.at(t0+dt)[0]
            q[self._qi] = arm
            q[27:30] = start[27:30] + v*dt
            q[30:34] = start[30:34]
            mj.mju_quatIntegrate(q[30:34], w_body, dt)
            if B is not None:
                base = -B @ (arm-arm_start)
                q[:3] = start[:3] + base[:3]
                q[3:7] = start[3:7]
                mj.mju_quatIntegrate(q[3:7], base[3:], 1.)
            if not np.isfinite(q).all() or not self._clear(False, margin):
                return False
        return True

    def check(self, qpos27, p, R, v=None, omega=None, *, allow_pads=False,
              margin=.006, base_vel=None, finger_vel=None):
        """Return local clearance and linear inequalities in arm velocities.

        p, R and optional v, omega specify estimated target origin, orientation,
        linear and angular velocities in world. base_vel follows MuJoCo qvel[:6].
        Optional finger_vel has left then right hinge rates. allow_pads only
        permits pads on their assigned disk. Adjacent finger shanks still have
        to clear that disk, with a smaller allowance for the pad overhang.
        """
        m, d = self._m, self._d
        R = self._load(qpos27, p, R, margin)
        known = self._known
        known.fill(0.)
        if base_vel is not None:
            known[:6] = base_vel
        if finger_vel is not None:
            known[self._finger] = finger_vel
        if v is not None:
            known[self._tv:self._tv+3] = v
        if omega is not None:
            known[self._tv+3:self._tv+6] = R.T @ omega
        if not np.isfinite(known).all():
            raise ValueError("Non-finite observation")
        mj.mj_fwdKinematics(m, d)
        radius = margin + self.influence
        indices = self._near_pairs(radius)
        if allow_pads:
            indices = indices[~self._pad[indices]]
        left, right = self._i[indices], self._j[indices]
        segments = np.empty((len(indices), 6))
        distances = np.fromiter(
            (mj.mj_geomDistance(m, d, i, j, radius, seg)
             for i, j, seg in zip(left, right, segments)),
            dtype=float, count=len(indices))
        keep = distances < radius
        if not keep.any():
            return CollisionResult(np.empty((0, 14)), np.empty(0), radius, "",
                                   False, True, (), np.empty(0), np.empty(0))
        ks, gaps, segments = indices[keep], distances[keep], segments[keep]
        nearest_idx = int(gaps.argmin())
        nearest = float(gaps[nearest_idx])
        pair = self._names[ks[nearest_idx]]
        limits = np.minimum(self._cap[int(allow_pads), ks], margin)
        safe = bool(nearest > 0 and np.all(gaps >= limits))

        # Closest surface points are returned in geom1 -> geom2 order.
        # Negative gaps reverse their displacement in a penetration.
        diff = segments[:, 3:] - segments[:, :3]
        lengths = np.linalg.norm(diff, axis=1)
        degenerate = lengths < 1e-10
        if degenerate.any():
            # Coincident witnesses have no reliable normal. Fail closed.
            safe = False
            nearest, pair = min(0., nearest), self._names[ks[degenerate.argmax()]]
        normals = diff / np.copysign(np.maximum(lengths, 1e-10), gaps)[:, None]
        # Batch the projections. Only the two point-Jacobian calls per
        # active pair need to cross the Python / MuJoCo boundary.
        bodies = m.geom_bodyid
        jac = np.empty((len(ks), 3, m.nv))
        jac2 = np.empty_like(jac)
        for bi, bj, seg, ji, jj in zip(bodies[self._i[ks]], bodies[self._j[ks]],
                                        segments, jac, jac2):
            mj.mj_jac(m, d, ji, None, seg[:3], bi)
            mj.mj_jac(m, d, jj, None, seg[3:], bj)
        jac2 -= jac
        grad = np.einsum('ij,ijk->ik', normals, jac2)
        A = grad[:, self._arm]
        b = self.gain * (limits - gaps) - grad @ known
        # For zero arm authority (e.g. two buses) expose the violation via
        # safe/collision and a nonzero infeasible RHS if approaching.
        relevant = (np.max(np.abs(A), axis=1) >= 1e-10) | (b > 0)
        names = tuple(self._names[k] for k in ks[relevant])
        return CollisionResult(A[relevant], b[relevant], nearest, pair,
                               nearest <= 0., safe, names, gaps[relevant], limits[relevant])
