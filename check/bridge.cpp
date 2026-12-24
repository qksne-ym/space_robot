// Narrow C interface for the dual-Rizon4 feasibility check. No integration here.
#include "dynamic_wrapper.h"
#include <memory>
using namespace Eigen;
using Rows = Matrix<double, Dynamic, Dynamic, RowMajor>;
struct Model {
  Robot r;
  mnplt::Wrapper w;
  int wrist[2] = {-1, -1};
};

extern "C" Model* open_model(const char* path) {
  try {
    auto ctx = std::make_unique<Model>();
    Robot& r = ctx->r;
    r.num_active_q = r.n_links_joints = 0;
    urdf2robot(path, false, r);
    if (r.num_active_q != 20 || r.n_links_joints != 20) return nullptr;
    for (const auto &j : r.joints) {
      if (j.type != 1 || j.id != j.active_q_id) return nullptr;
      if (j.name == "left_joint7") ctx->wrist[0] = j.id;
      if (j.name == "right_joint7") ctx->wrist[1] = j.id;
    }
    if (ctx->wrist[0] < 0 || ctx->wrist[1] < 0) return nullptr;
    ctx->w.init(r);
    return ctx.release();
  } catch (...) { return nullptr; }
}
extern "C" void close_model(Model* ctx) { delete ctx; }
extern "C" const char* joint_name(Model* ctx, int i) {
  return ctx->r.joints.at(i).name.c_str();
}

// q = [base xyz, base quaternion wxyz, 20 hinges].
// v uses MuJoCo order: world linear velocity, body angular velocity, hinges.
// Output J maps v to world site linear/angular velocities. H excludes armature.
extern "C" int evaluate(Model* ctx, const double *q, const double *v,
                        const double *tips, double *xyz, double *jac,
                        double *mass, double *bias) {
  try {
    const auto& r = ctx->r;
    auto& w = ctx->w;
    const int n = r.num_active_q, nv = n + 6;
    const Vector3d rc = r.base_link.transform.topRightCorner<3,1>();
    w.R0 = Quaterniond(q[3],q[4],q[5],q[6]).normalized().toRotationMatrix();
    w.r0 = Map<const Vector3d>(q) + w.R0 * rc;
    w.qm = Map<const VectorXd>(q+7, n);
    // Shift from freejoint origin to the center of the merged base and
    // swap linear/angular order for mnplt. Allow a non-zero base COM offset.
    Matrix6d T = Matrix6d::Zero();
    T.topRightCorner<3,3>().setIdentity();
    T.bottomLeftCorner<3,3>().setIdentity();
    T.bottomRightCorner<3,3>() = -w.R0 * SkewSym(rc);
    w.u0 = T * Map<const Vector6d>(v);
    w.um = Map<const VectorXd>(v+6,n);
    mnplt::kinematics(r,w);
    mnplt::diffKinematics(r,w);
    // Use the rotations directly, bypassing the bad translation write in step().
    w.I0_inertialCCS = w.R0 * w.I0m[0] * w.R0.transpose();
    for(int i=0; i<n; ++i)
      w.Im_inertialCCS[i] = w.RL[i] * w.I0m[i+1] * w.RL[i].transpose();
    MCB(r,w.I0_inertialCCS,w.Im_inertialCCS,w.Bij,w.Bi0,w.M0_tilde,w.Mm_tilde);
    GIM(r,w.M0_tilde,w.Mm_tilde,w.Bij,w.Bi0,w.P0,w.pm,w.H0,w.H0m,w.Hm);
    Map<Rows> H(mass,nv,nv);
    H << T.transpose()*w.H0*T, T.transpose()*w.H0m, w.H0m.transpose()*T, w.Hm;
    mnplt::velocity(r,w);
    // Zero MuJoCo acceleration implies centripetal acceleration at the COM.
    Vector3d omega = w.u0.head<3>();
    w.u0dot.setZero();
    w.u0dot.tail<3>() = w.R0 * omega.cross(omega.cross(rc));
    w.umdot.setZero(n);
    mnplt::acceleration(r,w);
    mnplt::inverseDynamic(r,w);
    Map<VectorXd> c(bias,nv);
    c << T.transpose()*w.tau0, w.taum;
    Map<Rows> J(jac,12,nv);
    for(int s=0; s<2; ++s) {
      const int i = ctx->wrist[s];
      Map<Vector3d> p(xyz+3*s);
      p = w.rL[i] + w.RL[i] * Map<const Vector3d>(tips+3*s);
      Matrix6d J0;
      MatrixXd Jm;
      Jacob(r,p,w.r0,w.rL,w.P0,w.pm,i,J0,Jm);
      Matrix6d base = J0 * T;
      J.middleRows(6*s,6) << base.bottomRows<3>(), Jm.bottomRows(3),
                             base.topRows<3>(), Jm.topRows(3);
    }
    return H.allFinite() && J.allFinite() && c.allFinite() ? 0 : -1;
  } catch (...) { return -2; }
}
