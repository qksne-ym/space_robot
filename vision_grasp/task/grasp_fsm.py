"""The controller has no MuJoCo plant handle or target truth."""
from time import perf_counter
import numpy as np

from vision_grasp.planning.grasp_planner import Planner, goals
from vision_grasp.planning.trajectory import blend
from vision_grasp.control.arm_controller import Arms
from vision_grasp.control.admittance import Compliance
from vision_grasp.control.gripper_controller import Hands


class Grasp:
    def __init__(self, cfg, model, bridge, guard):
        self.cfg = cfg
        self.dt = cfg.sample_s
        self.arms = Arms(model,bridge,self.dt)
        self.plan = Planner(model,self.arms,guard)
        self.hands = Hands(cfg)
        self.flex = Compliance(self.dt)
        self.stage = 'SEARCH'
        self.since = self.time = self.dwell = self.lost = 0.
        self.events = []
        self.depth = .15
        self.retries = 0
        self.last_est = None
        self.message = ''
        self.ref = None
        self.errors = np.zeros(4)
        self.locked = None
        self.pulse = False
        self.feed_time = 0.

    def enter(self, stage, why):
        self.events.append(dict(t=round(self.time,5),stage=stage,reason=why))
        if stage=='APPROACH':
            self.feed_time = 0.
        self.stage,self.since,self.dwell = stage,self.time,0.
        self.message = why

    def retry(self, reason):
        if self.stage in ('RELEASE','RETREAT','ABORT'):
            return
        self.retries += 1
        self.enter('RELEASE',reason)
        self.old_depth = self.depth

    def stable(self,ok,seconds):
        self.dwell = self.dwell+self.dt if ok else 0.
        return self.dwell+1e-10>=seconds

    def gate(self,pos,axis,v,est):
        arms = self.arms
        dx = pos-arms.x
        axial = np.sum(dx*axis,axis=1)
        radial = np.linalg.norm(dx-axial[:,None]*axis,axis=1)
        tilt = np.arccos(np.clip(np.sum(axis*arms.z,axis=1),-1,1))
        rel = np.linalg.norm(v-arms.vel,axis=1)
        self.errors[:] = max(radial),max(abs(axial)),max(tilt),max(rel)
        uncertainty = 3*(est.sigma_p+.74*est.sigma_r)
        lat,dep,angle,speed = self.errors
        budget = uncertainty+speed*.15+.001
        return (lat<.003 and dep<.002 and angle<np.deg2rad(2) and speed<.005
                and lat+.075*angle+budget < .019 and dep+budget < .011)

    def tick(self, obs, est):
        t = self.time = obs.time
        arms, plan, cfg = self.arms,self.plan,self.cfg
        arms.update(obs)
        self.pulse = False
        fresh = est is not None and est.age<=cfg.stale
        self.lost = 0. if fresh else self.lost+self.dt
        if fresh:
            self.last_est = est
        if obs.touch.bumper:
            self.enter('ABORT','non-pad collision')
        # Before alignment, a nominal retreat to 100 mm can actually move
        # an unaligned wrist closer. Stop instead of running the near-field retry.
        if self.stage in ('SEARCH','TURN','MATCH','SYNC','LOST') and obs.touch.load.max()>.1:
            self.enter('ABORT','pad contact before alignment')
        if self.stage=='RETREAT' and not fresh:
            self.enter('ABORT','lost vision during retreat')
        if self.stage=='SEARCH' and fresh and est.streak>=5 and est.count>=8:
            if np.linalg.norm(est.v)>.09 or np.linalg.norm(est.omega)>.14:
                self.enter('ABORT','outside motion envelope')
            else:
                tic = perf_counter()
                if plan.intercept(obs,est):
                    self.depth = plan.turn_depth
                    self.enter('TURN','dual IK and sampled clearance passed')
                else:
                    self.enter('ABORT',plan.reason)
                plan.elapsed.append(perf_counter()-tic)
        if self.stage in ('SEARCH','ABORT','DONE'):
            return arms.q.copy(), self.hands.update(obs.touch,False)
        holding = self.stage in ('CLOSE','HOLD') and (self.hands.filtered>.25).any()
        if not fresh and not holding:
            if self.stage in ('APPROACH','SYNC','MATCH','TURN','CLOSE'):
                self.resume = self.stage
                self.enter('LOST','measurement too old')
                self.freeze = arms.q.copy()
            if self.stage=='LOST':
                if self.lost>1.5:
                    self.enter('ABORT','observation timeout')
                return self.freeze, self.hands.update(obs.touch,False)
        if self.stage=='LOST':
            if not fresh or est.streak<3:
                return self.freeze,self.hands.update(obs.touch,False)
            arms.rate.fill(0.)
            if self.resume=='TURN':
                if not plan.intercept(obs,est):
                    self.enter('ABORT','no intercept after gap')
                    return arms.q,self.hands.cmd
                self.enter('TURN','new trajectory after gap')
            else:
                self.start_depth = self.depth
                if self.resume in ('CLOSE','APPROACH'):
                    self.enter('APPROACH','resume with limited advance')
                else:
                    self.enter('MATCH','resynchronize')
                    self.start_x,self.start_z = arms.x.copy(),arms.z.copy()
        # Bound extrapolation during extended post-contact occlusion.
        if est is None:
            est = self.last_est
        if fresh:
            plan.check(obs,est,self.stage in ('APPROACH','CLOSE','HOLD','RETREAT','RELEASE'),self.stage=='TURN')
        region = plan.region if fresh else None
        if obs.touch.load.max()>cfg.max_force:
            self.retry('excessive pad load')
        if region is not None and region.collision:
            if holding:
                self.retry('estimated penetration: '+region.pair)
            elif self.stage not in ('RELEASE','RETREAT'):
                self.enter('ABORT','estimated collision: '+region.pair)
                return arms.q,self.hands.update(obs.touch,False)
        if arms.fails>8:
            if self.stage in ('TURN','MATCH','RETREAT'):
                self.enter('ABORT','persistent constraint conflict')
                return arms.q.copy(),self.hands.update(obs.touch,False)
            self.retry('infeasible QP')
            arms.fails = 0
        if self.stage not in ('CLOSE','HOLD','RELEASE','RETREAT') and obs.touch.load.max()>.1:
            self.retry('premature contact')
        if self.stage=='TURN':
            if t<plan.limit:
                return arms.swing(plan.path.at(t),region),self.hands.update(obs.touch,False)
            self.start_x,self.start_z = arms.x.copy(),arms.z.copy()
            self.enter('MATCH','wrist turn completed')
        elapsed = t-self.since
        if self.stage=='RELEASE':
            if elapsed<.65:
                return arms.q.copy(),self.hands.update(obs.touch,False)
            if not fresh:
                self.enter('ABORT','release without vision')
                return arms.q.copy(),self.hands.update(obs.touch,False)
            self.flex = Compliance(self.dt)
            self.enter('RETREAT','load removed')
            elapsed = 0.
        speed = 0.
        if self.stage=='RETREAT':
            s,ds,_ = blend(elapsed,3.)
            self.depth = self.old_depth+(.1-self.old_depth)*s
            speed = (.1-self.old_depth)*ds
            if elapsed>=3.:
                if self.retries>=cfg.max_attempts:
                    self.enter('ABORT','retry limit')
                else:
                    self.enter('SYNC','attempt another capture')
        if self.stage=='MATCH':
            self.depth = .10
        if self.stage=='APPROACH':
            duration = max(1.,(self.start_depth-cfg.depth)*1.875/.015)
            # A late/invalid frame slows axial feed before the hard timeout.
            feed = 1. if est.streak and est.age<=cfg.delay+1.3/cfg.hz+2*cfg.jitter else .25
            self.feed_time += self.dt*feed
            s,ds,_ = blend(self.feed_time,duration)
            ds *= feed
            self.depth = self.start_depth+(cfg.depth-self.start_depth)*s
            speed = (cfg.depth-self.start_depth)*ds
        pos,z,v,zdot = goals(est,self.depth,self.dt)
        v -= speed*z
        ready = self.gate(pos,z,v,est)
        self.ref = pos
        kp = 4.
        if self.stage=='MATCH':
            s,ds,_ = blend(elapsed,3.2)
            v = s*v + ds*(pos-self.start_x)
            zdot = s*zdot + ds*(z-self.start_z)
            pos = self.start_x+s*(pos-self.start_x)
            z = self.start_z+s*(z-self.start_z)
            if elapsed>=3.2:
                self.enter('SYNC','moving pre-grasp')
        elif self.stage=='SYNC':
            if self.stable(ready and fresh,.25 if cfg.task!='track' else 2.):
                self.start_depth = self.depth
                if cfg.task=='track':
                    self.enter('DONE','synchronized at standoff')
                else:
                    self.enter('APPROACH','matched velocities')
            elif elapsed>5.:
                self.enter('ABORT','cannot synchronize')
        elif self.stage=='APPROACH':
            if self.stable(ready and fresh and est.streak>=2 and self.feed_time>=duration,.2):
                self.enter('CLOSE','relative position, velocity and uncertainty passed')
                self.flex = Compliance(self.dt)
            elif elapsed>duration+4:
                self.retry('could not align')
        if self.stage in ('CLOSE','HOLD'):
            active = self.hands.filtered > cfg.min_force
            dx,dv = self.flex.update(obs.touch.force)
            touching = np.any(active)
            if touching:
                pos = pos+dx
                v = v+dv
                kp = 2.5
            if self.stage=='CLOSE':
                if self.stable(active.all(),.25):
                    self.locked = t
                    self.enter('HOLD','six pads carry load')
                elif t-self.since>2.5:
                    self.retry('incomplete grasp')
            else:
                self.pulse = 1.0<=elapsed<1.15
                if self.stable(not active.all(),.10) or self.hands.slipping>.4:
                    self.retry('contact loss or slip')
                elif elapsed>=cfg.hold-1e-8:
                    self.enter('DONE','hold completed')
        vp = v+kp*(pos-arms.x)
        vz = zdot+kp*(z-arms.z)
        if not fresh:
            # Loaded grasp: follow measured motion with force-limited compliance.
            vp = arms.vel+.35*self.flex.v
            vz = np.cross(arms.v.reshape(2,6)[:,3:],arms.z)
        roll = (arms.z@est.omega) if holding and fresh else None
        cmd = arms.servo(vp,vz,region,holding,roll)
        return cmd,self.hands.update(obs.touch,self.stage in ('CLOSE','HOLD','DONE'))
