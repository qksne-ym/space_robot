"""V2 guidance. The V1 tactile closure, load handoff and release remain shared."""
from time import perf_counter
import numpy as np
from vision_grasp.task.grasp_fsm import Grasp
from vision_grasp.control.admittance import Compliance
from vision_grasp.control.redundancy_control import RedundantArms
from vision_grasp.control.adaptive_approach import Approach
from vision_grasp.estimation.uncertainty import ready, budget
from vision_grasp.estimation.contact_update import ContactUpdate
from vision_grasp.planning.grasp_planner import Planner, goals
from vision_grasp.planning.trajectory import blend
from vision_grasp.planning.reachability import Schedule, DualIK
from vision_grasp.planning.intercept_optimizer import WindowPlanner


class SeedOnlyPlanner(Planner):
    """Ablation: keep the original time law and score alternative IK endpoints."""
    def _ik(self,start,pos,axis):
        if not hasattr(self,'ik'):
            self.ik = DualIK(self.m)
        sols = []
        q0 = start[self.ik.qi]
        for _,q in self.ik.seeds(q0):
            answer = self.ik.solve(start,q,pos,axis)
            if answer is not None:
                sols.append(answer)
        if sols:
            s = max(sols,key=lambda x:x.sigma+.02*x.margin-.004*np.linalg.norm(x.q-q0))
            return s.q,s.sigma


class GuidedGrasp(Grasp):
    def __init__(self,cfg,model,bridge,guard,variant):
        super().__init__(cfg,model,bridge,guard)
        self.variant = variant
        self.full = variant in ('full','no_mpc')
        self.protect = self.full or variant=='guard'
        self.arms = RedundantArms(model,bridge,self.dt)
        self.arms.optimization = self.full or variant=='redundancy'
        if self.full:
            self.plan = WindowPlanner(model,self.arms,guard,cfg,cfg.realtime or cfg.viewer)
        else:
            cls = SeedOnlyPlanner if variant=='multi_seed' else Planner
            self.plan = cls(model,self.arms,guard)
        self.approach = Approach(model,guard,variant=='full')
        self.schedule = Schedule(5.4,1.9,3.4) if variant=='timing' else Schedule(5.4,3.2,9.055825)
        self.width = (0.,0.)
        self.min_sigma = 1.
        self.requests = 0
        self.contact_update = ContactUpdate(model)
        self.max_radial = 0.
        self.forecast_error = 0.
        self.cancel_reason = ''

    def close(self):
        if self.full:
            self.plan.close()

    def enter(self,stage,why):
        super().enter(stage,why)
        if stage=='APPROACH':
            a = self.approach
            a.abort = ''
            a.speed = a.pause = 0.
            a.alpha = 1.
            a.mpc.u.fill(1.)
            a.mpc.last = -1.

    def gate(self,pos,axis,v,est):
        legacy = super().gate(pos,axis,v,est)
        if not self.full:
            return legacy
        lat,dep,ang,speed = self.errors
        self.width = budget(est,self.depth,.15)
        extra = speed*.15+.001
        return (lat<.003 and dep<.002 and ang<np.deg2rad(2.) and speed<.005
                and lat+.075*ang+self.width[0]+extra<.019
                and dep+self.width[1]+extra<.011)

    def _wait(self,obs):
        return self.arms.q.copy(), self.hands.update(obs.touch,False)

    def _stop(self,obs,why):
        self.enter('ABORT',why)
        return self._wait(obs)

    def _start(self,obs,est,fresh):
        t = obs.time
        plan = self.plan
        if self.stage=='SEARCH':
            if self.full and est is None and t>max(.85,self.cfg.delay+4./self.cfg.hz+3*self.cfg.jitter):
                return self._stop(obs,'no initial observations')
            if self.full and fresh and est.streak>=4 and est.sigma_p<.01:
                # Conservative outer radius for this model only. Do not treat
                # a noisy single estimate as evidence of structural infeasibility.
                separation = np.linalg.norm(goals(est,.15)[0]-obs.qpos[:3],axis=1)
                if min(separation)-3.*(est.sigma_p+.9*est.sigma_r)>3.:
                    return self._stop(obs,'outside servicer reach')
            if not fresh or not (ready(est) if self.full else est.streak>=5 and est.count>=8):
                if self.full and t>=10.:
                    return self._stop(obs,'insufficient visual confidence')
                return self._wait(obs)
            if np.linalg.norm(est.v)>.09 or np.linalg.norm(est.omega)>.14:
                return self._stop(obs,'outside motion envelope')
            if self.full:
                if self.requests>=3:
                    return self._stop(obs,"intercept retry limit")
                plan.request(obs,est)
                self.requests += 1
                self.enter('PLAN','search prospective capture times')
            else:
                tic = perf_counter()
                found = plan.intercept(obs,est)
                plan.elapsed.append(perf_counter()-tic)
                if not found:
                    return self._stop(obs,plan.reason)
                self.depth = plan.turn_depth
                self.enter('TURN','dual IK and sampled clearance passed')
        if self.stage=='PLAN':
            result = plan.poll(obs,est if fresh else None)
            if result=='waiting':
                return self._wait(obs)
            if result=='reject':
                if self.requests<2 and t<6.:
                    self.enter('SEARCH','refresh prediction after infeasible window')
                    return self._wait(obs)
                return self._stop(obs,plan.reason)
            if result=='expired' or not fresh or est.streak<3:
                if self.requests>=3:
                    return self._stop(obs,'forecast or planning deadline expired')
                self.enter('SEARCH','discard stale intercept')
                return self._wait(obs)
            self.depth = plan.turn_depth
            self.schedule = plan.chosen.timing
            self.enter('TURN','validated '+plan.chosen.seed+' window')
        return None

    def tick(self,obs,est):
        if self.stage in ('CLOSE','HOLD','RELEASE','RETREAT'):
            # Use the same six individual load servos, tactile thresholds,
            # disturbance and independent acceptance criteria as the baseline.
            if (self.full and self.stage in ('CLOSE','HOLD') and est is not None
                    and est.age<=self.cfg.stale and self.width[0]>.003):
                est = self.contact_update.correct(obs,est)
            return super().tick(obs,est)
        self.time = t = obs.time
        cfg,a,plan = self.cfg,self.arms,self.plan
        a.update(obs)
        self.pulse = False
        fresh = est is not None and est.age<=cfg.stale
        self.lost = 0. if fresh else self.lost+self.dt
        if fresh:
            self.last_est = est
        if obs.touch.bumper:
            return self._stop(obs,'non-pad collision')
        if obs.touch.load.max()>.1:
            if self.stage=='APPROACH':
                self.retry('premature contact')
                return self._wait(obs)
            return self._stop(obs,'pad contact before alignment')
        if self.stage in ('SEARCH','PLAN'):
            cmd = self._start(obs,est,fresh)
            if cmd is not None:
                return cmd
        if not fresh:
            if self.stage!='LOST':
                self.resume,self.freeze = self.stage,a.q.copy()
                self.enter('LOST','measurement too old')
            if self.lost>1.5:
                return self._stop(obs,'observation timeout')
            return self.freeze,self.hands.update(obs.touch,False)
        if self.stage=='LOST':
            if est.streak<3:
                return self.freeze,self.hands.update(obs.touch,False)
            a.rate.fill(0.)
            if self.resume=='TURN':
                self.enter('SEARCH','recompute window after gap')
                return self._wait(obs)
            if self.resume in ('APPROACH','CLOSE'):
                self.start_depth = self.depth
                self.enter('APPROACH','reacquired, recheck feed')
            else:
                self.start_x,self.start_z = a.x.copy(),a.z.copy()
                self.enter('MATCH','resynchronize')
        plan.check(obs,est,self.stage=='APPROACH',self.stage=='TURN')
        region = plan.region
        if region.collision:
            return self._stop(obs,'estimated collision: '+region.pair)
        if a.fails>8:
            return self._stop(obs,'persistent constraint conflict')
        if self.stage=='TURN':
            if t < plan.limit:
                if self.full:
                    xf = goals(est,plan.turn_depth,plan.limit-t)[0]
                    self.forecast_error = float(np.linalg.norm(xf-plan.forecast,axis=1).max())
                    if self.forecast_error>.065 and plan.limit-t>1.:
                        self.enter('SEARCH','large prediction change: stop and replan')
                        a.rate.fill(0.)
                        return self._wait(obs)
                return a.swing(plan.path.at(t),region),self.hands.update(obs.touch,False)
            self.start_x,self.start_z = a.x.copy(),a.z.copy()
            self.enter('MATCH','wrist turn completed')
        elapsed = t-self.since
        speed = 0.
        if self.stage=='MATCH':
            self.depth = .10
        if self.stage=='APPROACH':
            duration = max(1.,self.schedule.approach*(self.start_depth-cfg.depth)/(.10-cfg.depth))
            feed = 1. if est.streak and est.age<=cfg.delay+1.3/cfg.hz+2*cfg.jitter else .25
            if self.protect:
                if self.full:
                    self.width = budget(est,self.depth,.15)
                else:
                    self.width = (3*(est.sigma_p+.74*est.sigma_r),)*2
                nominal = (self.start_depth-cfg.depth)*blend(self.feed_time,duration)[1]
                feed = self.approach.update(obs,est,a,self.depth,nominal,self.width,feed,self.dt)
                self.max_radial = max(self.max_radial,self.approach.radial)
                if self.approach.abort:
                    self.cancel_reason = self.approach.abort
                    return self._stop(obs,self.cancel_reason)
            self.feed_time += self.dt*feed
            s,ds,_ = blend(self.feed_time,duration)
            self.depth = self.start_depth+(cfg.depth-self.start_depth)*s
            speed = (cfg.depth-self.start_depth)*ds*feed
        pos,z,v,zdot = goals(est,self.depth,self.dt)
        v -= speed*z
        ok = self.gate(pos,z,v,est)
        self.ref = pos
        if self.stage=='MATCH':
            s,ds,_ = blend(elapsed,self.schedule.match)
            v = s*v + ds*(pos-self.start_x)
            zdot = s*zdot + ds*(z-self.start_z)
            pos = self.start_x+s*(pos-self.start_x)
            z = self.start_z+s*(z-self.start_z)
            if elapsed>=self.schedule.match:
                self.enter('SYNC','moving pre-grasp')
        elif self.stage=='SYNC':
            if self.stable(ok,.25 if cfg.task!='track' else 2.):
                self.start_depth = self.depth
                if cfg.task=='track':
                    self.enter('DONE','synchronized at standoff')
                else:
                    self.enter('APPROACH','matched velocities')
            elif elapsed>5.:
                return self._stop(obs,'cannot synchronize')
        elif self.stage=='APPROACH':
            self.min_sigma = min(self.min_sigma,a.sigma)
            if self.stable(ok and est.streak>=2 and self.feed_time>=duration,.2):
                self.enter('CLOSE','relative position, velocity and uncertainty passed')
                self.flex = Compliance(self.dt)
            elif elapsed>duration+4.:
                self.retry('could not align')
        cmd = a.servo(v+4.*(pos-a.x),zdot+4.*(z-a.z),region)
        return cmd,self.hands.update(obs.touch,self.stage=='CLOSE')
