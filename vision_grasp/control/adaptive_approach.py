"""Synchronize hands on the worst of their measured and predicted margins."""
import numpy as np
from vision_grasp.planning.rolling_optimizer import FeedMPC
from vision_grasp.planning.grasp_planner import goals
from vision_grasp.planning.trajectory import blend
from vision_grasp.task.safety_monitor import SafetyMonitor


def ramp(value,free,stop):
    return max(0.,min(1.,(stop-value)/(stop-free)))


def safe_fraction(lat,axial,angle,speed,sigma,width,clear):
    return min(ramp(lat,.001,.003),ramp(axial,.0016,.004),
               ramp(angle,np.deg2rad(1.),np.deg2rad(3.)),
               ramp(speed,.008,.025),ramp(-sigma,-.022,-.005),
               ramp(width[0],.011,.016),ramp(width[1],.006,.009),
               float(clear))


class Approach:
    def __init__(self,model,guard,use_mpc):
        self.monitor = SafetyMonitor(model,guard)
        self.mpc = FeedMPC()
        self.use_mpc = use_mpc
        self.alpha = 1.
        self.speed = self.pause = 0.
        self.radial = self.axis_error = self.tilt = self.relative = 0.
        self.pauses = self.realignments = 0
        self.abort = ''

    def update(self,obs,est,arms,depth,nominal,width,feed,dt):
        x,z,v,_ = goals(est,depth,dt)
        delta = x-arms.x
        dep = (delta*z).sum(axis=1)
        self.radial = float(np.linalg.norm(delta-dep[:,None]*z,axis=1).max())
        self.axis_error = float(abs(dep).max())
        self.tilt = float(np.arccos(np.clip((arms.z*z).sum(axis=1).min(),-1.,1.)))
        self.relative = float(np.linalg.norm(v+self.speed*z-arms.vel,axis=1).max())
        clear = self.monitor.forecast(obs,est)
        cap = min(feed,safe_fraction(self.radial,self.axis_error,self.tilt,
                   self.relative,arms.sigma,width,clear))
        relative = ((arms.vel-v)*z).sum(axis=1)
        if self.use_mpc:
            cap = self.mpc.command(obs.time,dep,relative,nominal,cap,self.alpha)
        self.alpha = min(self.alpha+dt*6.,cap)
        self.speed = self.alpha*nominal
        if self.alpha<=.001:
            self.pauses += 1
            self.pause += dt
        else:
            self.pause = 0.
        if self.radial>.005:
            self.realignments += 1
        if self.radial>=.010 or self.tilt>=.085 or self.axis_error>=.009 or self.pause>.65:
            self.abort = 'approach forecast unsafe' if not clear else 'lost approach margin'
        return self.alpha
