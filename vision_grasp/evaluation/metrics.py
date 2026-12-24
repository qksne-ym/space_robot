"""Privileged evaluator. None of its values flow back to the policy."""
from pathlib import Path
import csv
import json
from dataclasses import asdict
import numpy as np
from vision_grasp.config.settings import DISKS, SITES
from vision_grasp.estimation.predictor import log


def distribution(values, scale=1000.):
    if not len(values):
        return {}
    vals = scale*np.asarray(values)
    return dict(zip(('p50','p95','p99','max'),np.percentile(vals,[50,95,99,100]).round(5).tolist()))


class Score:
    def __init__(self, world):
        self.cfg = world.cfg
        m = world.m
        self.sites = world.sites
        self.target = world.target
        self.disks = [m.geom(n).id for n in DISKS]
        self.valid = {tuple(sorted((int(pad),int(self.disks[i//3])))):i
                      for pad,i in world.pads.items()}
        self.unexpected = set()
        self.times = []
        self.rows = []
        self.qpos = []
        self.load = []
        self.first = None
        self.start = None
        self.slip,self.twist = 0.,0.
        self.hold_s = self.valid_s = self.gap = self.longest = 0.
        self.margin,self.peak,self.base_motion = np.inf,0.,0.
        self.min_hold_force = np.inf
        self.peak_torque = self.impulse = 0.
        self.disturb_s = 0.
        self.vision_errors = []
        self.ages = []
        self.steps = []
        self.bad_qp = 0
        self.labels = ['time_s','stage','age_ms','pos_error_mm','att_error_deg',
            'left_tcp_mm','right_tcp_mm','max_axis_deg','base_deg','slip_mm',
            'drift_deg','control_physics_ms','plan_ms','min_margin_rad','pulse',
            'left1_N','left2_N','left3_N','right1_N','right2_N','right3_N']

    def sample(self, w, obs, policy, est, runtime, plan_ms, dt):
        # Inputs describe the start of the tick. The measured touch is from
        # the last completed integration. Pair validity comes from that solve.
        d,m = w.d,w.m
        t, stage = obs.time,policy.stage
        arms = policy.arms
        ids = set()
        for a,b in getattr(w,'contacts',()):
            key = tuple(sorted((int(a),int(b))))
            if key in self.valid:
                ids.add(self.valid[key])
            elif w.servicer[a] or w.servicer[b]:
                self.unexpected.add(' / '.join(m.geom(g).name or str(g) for g in key))
        load = obs.touch.load
        if ids and self.first is None:
            self.first = t
        if self.first is not None and t-self.first <= .1:
            self.impulse += float(load.sum())*dt
        self.peak = max(self.peak,float(w.peak))
        self.peak_torque = max(self.peak_torque,float(np.max(np.abs(d.qfrc_actuator[arms.vi]))))
        margin = float(np.min(np.minimum(arms.q-arms.limits[:,0],arms.limits[:,1]-arms.q)))
        self.margin = min(self.margin,margin)
        self.bad_qp += int(arms.fails>0)
        base = np.rad2deg(2*np.arccos(np.clip(abs(obs.qpos[3]),0.,1.)))
        self.base_motion = max(self.base_motion,float(base))
        p,R = d.xpos[self.target],d.xmat[self.target].reshape(3,3)
        err_p = err_R = age = np.nan
        if est is not None:
            age = est.age*1e3
            err_p = np.linalg.norm(est.p-p)*1e3
            err_R = np.rad2deg(np.linalg.norm(log(est.R@R.T)))
            self.ages.append(age)
            self.vision_errors.append((err_p,err_R))
        x = d.site_xpos[self.sites]
        desired = d.geom_xpos[self.disks]-R[:,0]*policy.depth
        error = np.linalg.norm(x-desired,axis=1)*1e3
        tilt = np.rad2deg(np.arccos(np.clip((arms.z@R[:,0]).min(),-1.,1.)))
        if stage=='HOLD' or (stage=='DONE' and policy.locked is not None):
            position = (x-p)@R
            orientation = R.T@d.site_xmat[self.sites].reshape(2,3,3)
            if self.start is None or self.start[0]!=policy.locked:
                self.start = (policy.locked,position.copy(),orientation.copy())
                self.hold_s = self.valid_s = self.gap = self.longest = 0.
                self.slip = self.twist = 0.
            self.hold_s = t-self.start[0]
            if self.hold_s>0:
                if len(ids)==6 and np.min(load)>=self.cfg.min_force:
                    self.valid_s += dt
                    self.gap = 0.
                else:
                    self.gap += dt
                    self.longest = max(self.gap,self.longest)
            self.min_hold_force = min(self.min_hold_force,float(np.min(load)))
            drift = np.linalg.norm(position-self.start[1],axis=1).max()
            delta = orientation @ self.start[2].transpose(0,2,1)
            angle = np.arccos(np.clip((np.trace(delta,axis1=1,axis2=2)-1.)/2.,-1.,1.)).max()
            self.slip = max(self.slip,float(1000*drift))
            self.twist = max(self.twist,float(np.rad2deg(angle)))
        self.disturb_s += dt*int(policy.pulse)
        self.steps.append(runtime)
        if self.cfg.detail:
            self.rows.append([round(t,6),stage,age,err_p,err_R,*error,tilt,base,self.slip,
                              self.twist,runtime*1e3,plan_ms,margin,int(policy.pulse),*load])
            self.qpos.append(d.qpos.copy())
            self.load.append(load.copy())

    def finish(self, policy, receiver, wall, realtime_miss, stream):
        cfg = self.cfg
        reasons = []
        if policy.stage!='DONE':
            reasons.append(policy.message if policy.stage=='ABORT' else 'timeout or stopped in '+policy.stage)
        if cfg.task=='grasp':
            if self.hold_s < cfg.hold-1e-6 or self.valid_s<.99*cfg.hold or self.longest>.05:
                reasons.append('insufficient verified six-pad hold')
            if self.slip>=3 or self.twist>=2:
                reasons.append('excessive relative drift')
            if self.peak>cfg.max_force:
                reasons.append('excessive force')
            if cfg.push and cfg.hold>1.2 and self.disturb_s<.14:
                reasons.append('disturbance not completed')
        elif self.first is not None:
            reasons.append('contact during non-contact tracking')
        if self.unexpected or self.margin<0:
            reasons.append('unexpected contact or arm limit violation')
        vis = np.asarray(self.vision_errors).reshape(-1,2)
        result = dict(success=not reasons, failure=reasons, config=asdict(cfg), events=policy.events,
            sim_s=round(policy.time,6),wall_s=round(wall,4),attempts=sum(e['stage']=='CLOSE' for e in policy.events),
            first_contact_s=None if self.first is None else round(self.first,6),
            hold_s=round(self.hold_s,6),six_pad_s=round(self.valid_s,6),
            longest_dropout_s=round(self.longest,6),max_slip_mm=round(self.slip,5),
            max_rotation_drift_deg=round(self.twist,5),peak_normal_N=round(self.peak,5),
            first_100ms_sum_normal_impulse_Ns=round(self.impulse,6),
            min_hold_N=None if self.min_hold_force==np.inf else round(self.min_hold_force,5),
            test_impulse_Ns=round(cfg.push*self.disturb_s,6),max_base_deg=round(self.base_motion,5),
            peak_servo_Nm=round(self.peak_torque,5),min_joint_margin_rad=round(self.margin,5),
            min_predicted_clearance_mm=None if not np.isfinite(policy.plan.worst_margin) else round(1000*policy.plan.worst_margin,4),
            unexpected_contacts=sorted(self.unexpected),qp_brakes=self.bad_qp,
            planning_updates=len(policy.plan.elapsed),intercepts=policy.plan.updates,
            max_rate_reference_rad_s=round(float(policy.arms.peak_rate),5),
            receiver=dict(receiver.stats), pose_error_mm=distribution(vis[:,0],1),
            pose_error_deg=distribution(vis[:,1],1),estimate_age_ms=distribution(self.ages,1),
            control_physics_ms=distribution(self.steps),planning_ms=distribution(policy.plan.elapsed),
            compute_overrun_fraction=float(np.mean(np.array(self.steps)>cfg.sample_s)),
            realtime_miss_ticks=realtime_miss, **stream)
        if cfg.detail:
            out = Path(cfg.out)
            out.mkdir(parents=True,exist_ok=True)
            with (out/'metrics.csv').open('w',newline='') as f:
                w = csv.writer(f)
                w.writerow(self.labels)
                w.writerows(self.rows)
            np.savez_compressed(out/'trajectory.npz',t=np.array([r[0] for r in self.rows]),
                    qpos=np.array(self.qpos),load=np.array(self.load),
                    stage=np.array([r[1] for r in self.rows]))
            (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        return result
