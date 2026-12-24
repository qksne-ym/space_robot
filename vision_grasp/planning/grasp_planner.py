"""Candidate intercepts and a C² joint trajectory, always in an estimated scene."""
from time import perf_counter
import numpy as np
import mujoco as mj
from vision_grasp.planning.trajectory import Quintic
from vision_grasp.control.visual_servo import solve_ik, skew
from vision_grasp.config.settings import SITES

OFFSETS = np.array([[-.63,.29,-.20],[-.63,-.29,-.20]])


def goals(est, depth, ahead=0.):
    r = est.omega*ahead
    a = np.linalg.norm(r)
    S = skew(r)
    R = (np.eye(3)+np.sinc(a/np.pi)*S+.5*np.sinc(a/(2*np.pi))**2*S@S)@est.R
    axis = np.tile(R[:,0],(2,1))
    lever = OFFSETS@R.T - depth*axis
    x = est.p+ahead*est.v+lever
    v = est.v+np.cross(est.omega,lever)
    return x,axis,v,np.cross(est.omega,axis)


class Planner:
    def __init__(self, m, arms, guard):
        self.arms,self.m,self.guard = arms,m,guard
        self.d = mj.MjData(m)
        self.sites = [m.site(n).id for n in SITES]
        self.path = None
        self.updates = 0
        self.limit = 0.
        self.region = None
        self.worst_margin = np.inf
        self.last = -1.
        self.elapsed = []
        self.forecast = None
        self.score = np.inf
        self.reason = ''
        self.turn_depth = .15

    def _ik(self, start, pos, axis):
        m,d,arms = self.m,self.d,self.arms
        d.qpos[:27] = start
        d.qpos[arms.qi[[5,12]]] = [2.98,3.32]
        for _ in range(30):
            mj.mj_fwdKinematics(m,d)
            x,J,_,_ = arms.bridge.compute(d)
            z = d.site_xmat[self.sites].reshape(2,3,3)[:,:,2]
            if np.linalg.norm(pos-x)+np.linalg.norm(axis-z)<.0002:
                jac = J[:,arms.cols]
                sigma = min(np.linalg.svd(jac,compute_uv=False))
                return d.qpos[arms.qi].copy(), sigma
            dq = solve_ik(J[:,arms.cols],z,pos-x,axis-z)
            q = d.qpos[arms.qi]+dq/max(1.,np.max(abs(dq))/.2)
            d.qpos[arms.qi] = np.clip(q,arms.limits[:,0]+.065,arms.limits[:,1]-.065)
        return None

    def intercept(self, obs, est, replan=False):
        arms = self.arms
        best = None
        t = obs.time
        times = [self.limit-t] if replan else [5.4,6.35]
        start = self.path.at(t) if replan else (arms.q,arms.qd,np.zeros(14))
        for depth in (.15,.14,.16,.135):
            answers = []
            for duration in times:
                pos,axis,_,_ = goals(est,depth,duration)
                answer = self._ik(obs.qpos,pos,axis)
                if answer is None:
                    continue
                end,sigma = answer
                margin = np.min(np.abs(arms.limits-end[:,None]))
                change = end-arms.q
                if 1.875*max(abs(change))/duration>1.49 and not replan:
                    continue
                score = (duration + .002/max(.001,sigma) + .03/margin +
                         np.linalg.norm(arms.B[:,arms.cols-6]@change))
                answers.append((score,end,duration,pos))
            for score,end,duration,pos in sorted(answers,key=lambda item:item[0]):
                path = Quintic(t,duration,start[0],end,*start[1:])
                if self.guard.path_clear(obs.qpos,path,t,duration,est.p,est.R,
                                         est.v,est.omega,margin=.006):
                    best = score,path,duration,pos
                    self.turn_depth = depth
                    break
            if best:
                break
        if best is None:
            self.reason = 'no collision-free common intercept'
            return False
        self.score,self.path,duration,self.forecast = best
        self.limit = t+duration
        self.updates += 1
        return True

    def check(self,obs,est,allow,turn=False):
        t = obs.time
        if t-self.last<.05-1e-8 and self.region is not None:
            return
        tic = perf_counter()
        self.last = t
        margin = .006 + min(.004, 2*(est.sigma_p+.7*est.sigma_r))
        self.region = self.guard.check(obs.qpos,est.p,est.R,est.v,est.omega,
            allow_pads=allow,margin=margin,base_vel=obs.qvel[:6])
        self.worst_margin = min(self.worst_margin,self.region.distance)
        if turn and self.limit-t>2.3 and self.path is not None:
            pos = goals(est,self.turn_depth,self.limit-t)[0]
            if np.max(np.linalg.norm(pos-self.forecast,axis=1))>.025:
                self.intercept(obs,est,True)
        self.elapsed.append(perf_counter()-tic)
