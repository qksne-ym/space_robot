"""PBVS with the mnplt inertia and Jacobian in MuJoCo coordinates."""
import numpy as np
from check.model import ARMS
from vision_grasp.control.visual_servo import qp, task_matrix, task_vector, Infeasible
from vision_grasp.config.settings import FINGERS


class Arms:
    def __init__(self, m, bridge, dt):
        self.bridge = bridge
        self.dt = dt
        joints = [m.joint(n).id for n in ARMS]
        self.qi, self.vi = m.jnt_qposadr[joints],m.jnt_dofadr[joints]
        self.fi = m.jnt_qposadr[[m.joint(n).id for n in FINGERS]]
        self.cols = bridge.arm_cols
        self.limits = m.jnt_range[joints]
        motors = [m.actuator(n).id for n in ARMS]
        if not np.array_equal(m.actuator_trnid[motors,0],joints):
            raise ValueError('Unexpected transmission')
        self.low,self.high = m.actuator_ctrlrange[motors].T
        self.kp,self.kv = m.actuator_gainprm[motors,0], -m.actuator_biasprm[motors,2]
        self.rate = np.zeros(14)
        self.fails = 0
        self.error = ''
        self.peak_rate = 0.

    def update(self, obs):
        self.q,self.qd = obs.qpos[self.qi],obs.qvel[self.vi]
        self.z = obs.z
        self.x,J,H,c = self.bridge.compute(obs)
        self.B = np.linalg.solve(H[:6,:6],H[:6,6:])
        self.Jm = J[:,self.cols]
        self.Jfree = self.Jm-J[:,:6]@self.B[:,self.cols-6]
        self.v = J @ obs.qvel[self.bridge.iv]
        self.vel = self.v.reshape(2,6)[:,:3]
        self.H = (H[6:,6:] - H[6:,:6]@self.B)[np.ix_(self.cols-6,self.cols-6)]
        self.bias = (c[6:]-self.B.T@c[:6])[self.cols-6]

    def _solve(self, H, f, guard):
        # Velocity damper before each hard limit. Bounds on reference rate and slew.
        low = np.maximum.reduce((np.full(14,-1.55),self.rate-5*self.dt,
                                (self.limits[:,0]+.04-self.q)*4.))
        high = np.minimum.reduce((np.full(14,1.55),self.rate+5*self.dt,
                                 (self.limits[:,1]-.04-self.q)*4.))
        try:
            self.rate = qp(H,f,low,high,guard)
            self.fails,self.error = 0,''
        except Infeasible as exc:
            # Brake with position servo. A persistent conflict leaves normal flight.
            self.fails += 1
            self.error = str(exc)
            self.rate.fill(0.)
        self.peak_rate = max(self.peak_rate,np.max(np.abs(self.rate)))
        return self.rate

    def swing(self, reference, guard):
        q,dq,ddq = reference
        desired = dq+4.*(q-self.q)
        rate = self._solve(np.eye(14),desired,guard)
        tau = self.H@ddq+self.bias if not self.fails else 0.
        return np.clip(self.q+(self.kv*rate+tau)/self.kp,self.low,self.high)

    def servo(self, vp, vz, guard, contact=False, roll=None):
        # After contact use measured base motion. Before contact use the
        # momentum relation for increments, keeping measured drift and fingers.
        J = self.Jm if contact else self.Jfree
        drift = (self.v-J@self.qd).reshape(2,6)
        A = task_matrix(J,self.z)
        b = task_vector(vp-drift[:,:3],vz-np.cross(drift[:,3:],self.z))
        if roll is not None:
            # Retain the approach direction under load, without locking roll.
            for j in (3,9):
                A[j:j+3] *= 1.2
                b[j:j+3] *= 1.2
            for i in (0,1):
                a = self.z[i] @ J[6*i+3:6*i+6]
                A = np.vstack((A,.10*a))
                b = np.append(b,.10*(roll[i]-self.z[i]@drift[i,3:]))
        damping = .008 if contact else .018
        H = A.T@A+damping**2*np.eye(14)
        f = A.T@b
        # Prefer low reaction and avoid joint extrema in the redundant directions.
        B = self.B[:,self.cols-6]
        H += .003*B.T@B
        mid = self.limits.mean(axis=1)
        f += .00002*(mid-self.q)/np.maximum(.1,np.min(np.abs(self.limits-self.q[:,None]),axis=1))**2
        rate = self._solve(H,f,guard)
        return np.clip(self.q+(self.kv*rate+self.bias)/self.kp,self.low,self.high)
