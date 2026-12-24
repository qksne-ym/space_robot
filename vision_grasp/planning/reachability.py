"""Screen turn, match, approach, closure and hold on an estimated private scene."""
from dataclasses import dataclass, field
from collections import Counter
import copy
import numpy as np
import mujoco as mj

from check.model import ARMS
from vision_grasp.config.settings import DEPTH, FINGERS
from vision_grasp.planning.grasp_planner import goals
from vision_grasp.planning.trajectory import blend, Quintic
from vision_grasp.planning.collision import CollisionGuard
from vision_grasp.planning.multi_seed_ik import DualIK


@dataclass(frozen=True)
class Schedule:
    turn: float
    match: float
    approach: float

    @property
    def close(self):
        return self.turn + self.match + .25 + self.approach + .20

    def distance(self, t, initial, depth):
        s = blend(t-self.turn, self.match)[0]
        r = blend(t-self.turn-self.match-.25, self.approach)[0]
        return initial+(.10-initial)*s+(depth-.10)*r


@dataclass
class Option:
    seed: str
    timing: Schedule
    distance: float
    turn: Quintic
    risk: float
    nodes: list = field(default_factory=list)
    cost: float = 0.
    sigma: float = 1.
    margin: float = 4.
    speed: float = 0.
    acceleration: float = 0.
    clearance: float = 10.
    base_angle: float = 0.
    dynamic_error: float = 0.

    def report(self):
        return dict(seed=self.seed, turn_s=self.timing.turn, match_s=self.timing.match,
                    approach_s=self.timing.approach, turn_depth_m=self.distance,
                    nominal_close_s=self.timing.close, samples=len(self.nodes),
                    cost=round(self.cost,4), min_sigma=round(self.sigma,6),
                    margin_rad=round(self.margin,5), rate_rad_s=round(self.speed,5),
                    accel_rad_s2=round(self.acceleration,5), clearance_mm=round(self.clearance*1000,4),
                    uncertainty_mm=round(self.risk*1000,3),
                    base_deg=round(float(np.rad2deg(self.base_angle)),4),
                    dynamic_error_mm=round(1000*self.dynamic_error,3))


class Preview:
    def __init__(self,m):
        self.ik = DualIK(m)
        self.guard = CollisionGuard(m)
        self.m = copy.copy(m)
        self.m.opt.timestep = .01
        self.d = mj.MjData(self.m)
        ids = [m.actuator(n).id for n in ARMS]
        self.ids = ids
        self.fingers = [m.actuator(n).id for n in FINGERS]
        self.kp = m.actuator_gainprm[ids,0]
        self.kv = -m.actuator_biasprm[ids,2]
        self.low,self.high = m.actuator_ctrlrange[ids].T
        self.rejected = Counter()

    def reject(self,reason):
        self.rejected[reason] += 1
        return False

    def screen(self, state, est, lag, opt, hold, depth=DEPTH):
        """Successive seeded IK tests branch continuity through the estimated hold."""
        ik, tm = self.ik,opt.timing
        turn = tm.turn
        p0,R0 = est.ahead(lag)
        a = opt.turn
        for u in np.linspace(0.,1.,13):
            q,dq,ddq = a.at(a.t+turn*u)
            opt.margin = min(opt.margin,float(min((q-ik.lo).min(),(ik.hi-q).min())))
            opt.speed = max(opt.speed,float(np.max(abs(dq))))
            opt.acceleration = max(opt.acceleration,float(np.max(abs(ddq))))
        if opt.margin<.04 or opt.speed>1.53 or opt.acceleration>4.95:
            return self.reject('turn bounds')
        if not self.guard.path_clear(state,a,a.t,turn,p0,R0,est.v,est.omega,samples=14):
            return self.reject('turn clearance')
        qs = state.copy()
        last = a.at(a.t+turn)[0]
        opt.nodes = [(turn,last)]
        last_rate = np.zeros(14)
        start = turn+tm.match+.25
        check_times = np.r_[np.linspace(turn,start,6)[1:],np.linspace(start,tm.close,8)[1:],
                            tm.close+np.array([.5,1.]),tm.close+1.+np.linspace(0.,hold,7)[1:]]
        for t in check_times:
            dist = tm.distance(t,opt.distance,depth)
            x,z,_,_ = goals(est,dist,lag+t)
            k = ik.solve(state,last,x,z,iterations=10,tol=.00025)
            if k is None:
                return self.reject('discontinuous IK')
            h = t-opt.nodes[-1][0]
            rate = (k.q-last)/h
            opt.speed = max(opt.speed,float(np.max(abs(rate))))
            opt.acceleration = max(opt.acceleration,float(np.max(abs(rate-last_rate))/h))
            opt.sigma = min(opt.sigma,k.sigma)
            opt.margin = min(opt.margin,k.margin)
            if opt.sigma < .008 or opt.speed>1.53 or opt.acceleration>4.95 or opt.margin<.04:
                return self.reject('future mobility')
            qs[ik.qi] = k.q
            p,R = est.ahead(lag+t)
            if not self.guard.clear(qs,p,R,allow_pads=t>=tm.close):
                return self.reject('future clearance')
            opt.nodes.append((float(t),k.q))
            last,last_rate = k.q,rate
        # Multi-objective ranking of feasible paths. Distances in m, angles in rad.
        # Avoid simultaneous large forearm rotations and unnecessarily abrupt
        # final insertion when a comparable, smoother window remains feasible.
        forearm = abs(opt.nodes[0][1][[4,11]]-state[ik.qi[[4,11]]])
        wrist_effort = .19*float(np.maximum(0.,forearm-.35).sum())
        fast_feed = max(0.,1.875*(.10-depth)/tm.approach-.040)
        opt.cost = (wrist_effort + 95.*fast_feed + tm.close*.20 + .095/max(.005,opt.sigma) + .10/opt.margin
                    + .20*opt.speed + .045*opt.acceleration + 7.*opt.risk
                    + .02*np.linalg.norm(last-state[ik.qi]))
        return True

    def dynamics(self,obs,est,lag,opt,depth=DEPTH):
        """Roll out position actuators with a free base in an independent MjData.

        Sample free-flight response with site corrections into initial hold.
        Fingers stay slightly open to avoid predicting fictitious sticking forces.
        """
        m,d,ik = self.m,self.d,self.ik
        mj.mj_resetData(m,d)
        d.qpos[:27],d.qvel[:26] = obs.qpos,obs.qvel
        p,R = est.ahead(lag)
        d.qpos[27:30] = p
        mj.mju_mat2Quat(d.qpos[30:34],R.ravel())
        d.qvel[26:32] = np.r_[est.v,R.T@est.omega]
        mj.mj_forward(m,d)
        tm = opt.timing
        qbase0 = d.qpos[3:7].copy()
        h = m.opt.timestep
        qi = ik.qi
        boundary = tm.turn
        match_origin = None
        for i in range(int((tm.close+1.5)/h)+1):
            t = i*h
            if t < tm.turn-1e-9:
                q,v,_ = opt.turn.at(opt.turn.t+t)
            else:
                # Refresh 100 ms ahead using the predicted moving base, avoiding
                # the several-centimeter error of a fixed-base playback.
                if t >= boundary-1e-8:
                    if match_origin is None:
                        match_origin = d.site_xpos[ik.sites].copy(), d.site_xmat[ik.sites].reshape(2,3,3)[:,:,2].copy()
                    boundary = t+.10
                    x,z = goals(est,tm.distance(boundary,opt.distance,depth),lag+boundary)[:2]
                    if boundary < tm.turn+tm.match:
                        u = blend(boundary-tm.turn,tm.match)[0]
                        x1,z1 = goals(est,.10,lag+boundary)[:2]
                        x = (1-u)*match_origin[0]+u*x1
                        z = (1-u)*match_origin[1]+u*z1
                        z /= np.linalg.norm(z,axis=1)[:,None]
                    q0 = d.qpos[qi].copy()
                    s = ik.solve(d.qpos[:27],q0,x,z,iterations=12,tol=.0002)
                    if s is None or s.sigma < .004:
                        return self.reject('rollout mobility')
                    v = (s.q-q0)/.1
                    if np.max(abs(v))>1.55:
                        return self.reject('rollout speed')
                q = q0 + (t+.10-boundary)*v
                d.ctrl[self.fingers] = .21*blend(t-tm.close,.8)[0]
            d.ctrl[self.ids] = np.clip(q+self.kv*v/self.kp,self.low,self.high)
            mj.mj_step(m,d)
            if d.ncon or d.warning.number.any():
                return self.reject('rollout contact or warning')
            if i%20:
                continue
            p,R = est.ahead(lag+t)
            reg = self.guard.check(d.qpos[:27],p,R,allow_pads=t>=tm.close)
            opt.clearance = min(opt.clearance,reg.distance)
            if reg.collision:
                return self.reject('rollout collision')
            opt.base_angle = max(opt.base_angle,2.*np.arccos(min(1.,abs(d.qpos[3:7]@qbase0))))
            if t > tm.turn+tm.match:
                goal = goals(est,tm.distance(t,opt.distance,depth),lag+t)[0]
                err = np.linalg.norm(d.site_xpos[ik.sites]-goal,axis=1).max()
                opt.dynamic_error = max(opt.dynamic_error,float(err))
        opt.cost += 6.*opt.base_angle + .001/max(.001,opt.clearance) + 3.*opt.dynamic_error
        return True
