"""Small dense convex QPs for two 7-axis arms, without a solver dependency."""
import numpy as np


def skew(a):
    x,y,z = a
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def task_matrix(J,z):
    # Site angular velocity to approach-axis derivative: w x z.
    A = J.copy()
    for i in (0,1):
        rows = slice(6*i+3,6*i+6)
        A[rows] = -.25*skew(z[i]) @ J[rows]
    return A


def task_vector(linear, axis):
    return np.concatenate((linear, .25*axis),axis=1).ravel()


def solve_ik(J, z, dx, dz, damping=.01):
    A = task_matrix(J,z)
    return np.linalg.solve(A.T@A + damping**2*np.eye(14), A.T@task_vector(dx,dz))


class Infeasible(Exception):
    pass


def qp(H, f, lo, hi, guard=None):
    """min .5 x'Hx - f'x, lo<=x<=hi, A x>=b. Dual active set.

    The unconstrained optimum usually passes. On violations solve the dual
    nonnegative quadratic system by moving toward its active-set minimizer.
    Do not emit an infeasible command on timeout or singular constraints.
    """
    x0 = np.linalg.solve(H,f)
    if (np.all(x0 >= lo) and np.all(x0 <= hi) and
            (guard is None or np.all(guard.A @ x0 >= guard.b))):
        return x0
    if np.any(lo>hi):
        raise Infeasible('inconsistent box')
    I = np.eye(len(x0))
    C = np.vstack((I,-I))
    rhs = np.concatenate((lo,-hi))
    if guard is not None and len(guard.b):
        C = np.vstack((C,guard.A))
        rhs = np.concatenate((rhs,guard.b))
    scales = np.maximum(np.linalg.norm(C,axis=1),1e-9)
    C, rhs = C/scales[:,None], rhs/scales
    W = np.linalg.solve(H,C.T)
    G = C@W
    g = rhs-C@x0
    lam = np.zeros(len(g))
    active = []
    for _ in range(45):
        residual = g-G@lam
        k = int(np.argmax(residual))
        if residual[k] <= 1e-8:
            return x0+W@lam
        if k in active:
            break
        active.append(k)
        for __ in range(len(active)+1):
            y = np.zeros_like(lam)
            try:
                y[active] = np.linalg.solve(G[np.ix_(active,active)],g[active])
            except np.linalg.LinAlgError:
                raise Infeasible('dependent constraints')
            bad = [j for j in active if y[j] <= 0.]
            if not bad:
                lam = y
                break
            step = min(lam[j]/max(lam[j]-y[j],1e-15) for j in bad)
            lam += step*(y-lam)
            active = [j for j in active if lam[j]>1e-12]
    raise Infeasible('no feasible optimum found in iteration budget')
