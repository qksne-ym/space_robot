"""Event-triggered dual intercept search. No plant object crosses the process boundary."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import perf_counter

import mujoco as mj
import numpy as np

from vision_grasp.config.settings import SCENE
from vision_grasp.estimation.uncertainty import budget
from vision_grasp.planning.grasp_planner import goals, Planner
from vision_grasp.planning.reachability import Preview, Schedule, Option, Quintic

# Simulated planning slot is identical in live, recorded and batch modes.
LEAD = 1.40
TIMES = (Schedule(3.8,1.65,2.95),Schedule(4.70,1.9,3.40),
         Schedule(5.25,2.35,4.90),Schedule(5.40,3.2,9.055825))


def search(pv, obs, est, lag, hold, depth, previous=None):
    started = perf_counter()
    pv.rejected.clear()
    candidates = []
    ik = pv.ik
    q = obs.qpos[ik.qi]
    tried = 0
    # Start with the fast grid and expand the slower candidates where needed.
    for k,tm in enumerate(TIMES):
        dist = (.145,.150,.140,.150)[k]
        ahead = lag+tm.turn
        risk = max(budget(est,depth,lag+tm.close))
        pos,z = goals(est,dist,ahead)[:2]
        # At the extreme range no IK initialization will help.
        if np.max(np.linalg.norm(pos-obs.qpos[:3],axis=1))>3.:
            pv.reject('outside reach envelope')
            continue
        for label,seed in ik.seeds(q,previous):
            if k!=1 and label not in ('wrist','right_fold','left_fold','dual_fold','previous'):
                continue
            tried += 1
            s = ik.solve(obs.qpos,seed,pos,z)
            if s is None:
                pv.reject('turn IK')
                continue
            path = Quintic(obs.time+lag,tm.turn,q,s.q,obs.qvel[ik.vi])
            opt = Option(label,tm,dist,path,risk)
            opt.sigma,opt.margin = s.sigma,s.margin
            if pv.screen(obs.qpos,est,lag,opt,hold,depth):
                candidates.append(opt)
    shortlist = []
    # Validate the best two survivors, trying up to four branches if necessary.
    candidates.sort(key=lambda c:c.cost)
    for opt in candidates[:4]:
        if pv.dynamics(obs,est,lag,opt,depth):
            shortlist.append(opt)
            if len(shortlist)==2:
                break
    selected = min(shortlist,key=lambda c:c.cost,default=None)
    return selected, dict(request_s=round(obs.time,5),attempted=tried,kinematic=len(candidates),
                         rejected=dict(pv.rejected),finalists=[o.report() for o in shortlist],
                         selected=selected.report() if selected else None,
                         computation_ms=round(1e3*(perf_counter()-started),3))


_worker = None


def _warmup(extended):
    global _worker
    if extended:
        from vision_grasp.sim.extended import enable_extended
        model = enable_extended()
    else:
        model = mj.MjModel.from_xml_path(str(SCENE))
    _worker = Preview(model)


def _run_job(args):
    return search(_worker,*args)


class WindowPlanner(Planner):
    def __init__(self, model, arms, guard, cfg, live):
        super().__init__(model,arms,guard)
        self.hold,self.depth = cfg.hold,cfg.depth
        self.pending = None
        self.history = []
        self.pool = None
        self.target = None
        self.deadline = 0.
        self.chosen = None
        self.invalidated = 0
        if live:
            self.pool = ProcessPoolExecutor(max_workers=1,mp_context=get_context('spawn'))
            self.pool.submit(_warmup,cfg.extended).result(timeout=30)
        else:
            self.preview = Preview(model)

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True,cancel_futures=True)

    def request(self,obs,est):
        self.deadline = obs.time+LEAD
        prior = self.chosen.nodes[0][1] if self.chosen is not None else None
        args = (obs,est,LEAD,self.hold,self.depth,prior)
        self.target = est
        self.pending = self.pool.submit(_run_job,args) if self.pool else search(self.preview,*args)

    def poll(self,obs,est):
        if obs.time+1e-9 < self.deadline:
            return 'waiting'
        if self.pool and not self.pending.done():
            return 'waiting'
        opt,record = self.pending.result() if self.pool else self.pending
        self.pending = None
        t = obs.time
        record['delivery_s'] = round(t,5)
        self.history.append(record)
        if opt is None:
            self.reason = 'no full path: '+max(record['rejected'],key=record['rejected'].get,default='unknown')
            return 'reject'
        predicted = goals(self.target,opt.distance,LEAD+opt.timing.turn)[0]
        revised = goals(est,opt.distance,opt.timing.turn)[0] if est is not None else None
        delta = 1. if revised is None else np.linalg.norm(predicted-revised,axis=1).max()
        record['forecast_change_mm'] = round(float(delta*1e3),3)
        if (t>self.deadline+.002 or delta>.045 or
                np.max(np.abs(self.arms.q-opt.turn.p))>.02):
            self.invalidated += 1
            record['discarded'] = True
            self.chosen = opt
            return 'expired'
        self.chosen = opt
        self.path = opt.turn
        self.limit,self.turn_depth = t+opt.timing.turn,opt.distance
        self.forecast = predicted
        self.updates += 1
        return 'selected'

    def check(self,obs,est,allow,turn=False):
        # Keep the selected elbow branch. Large deviations trigger a new window,
        # never V1's single-seed change of branch mid-swing.
        return super().check(obs,est,allow,False)
