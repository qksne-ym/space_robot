#include "dynamic_wrapper.h"

#include "urdf2robot.h"

namespace mnplt {

void (*control_callback)(const Robot &r, Wrapper &w) = nullptr;
void (*act_dyn_callback)(const Robot &r, Wrapper &w) = nullptr;

void kinematics(const Robot &r, Wrapper &w) {
  Kinematics(r, w.R0, w.r0, w.qm, w.RJ, w.RL, w.rJ, w.rL, w.e, w.g);
};

void diffKinematics(const Robot &r, Wrapper &w) {
  DiffKinematics(r, w.R0, w.r0, w.rL, w.e, w.g, w.Bij, w.Bi0, w.P0, w.pm);
}

void velocity(const Robot &r, Wrapper &w) {
  Velocities(r, w.Bi0, w.Bij, w.P0, w.pm, w.u0, w.um, w.t0, w.tL);
}

void acceleration(const Robot &r, Wrapper &w) {
  Accelerations(r, w.t0, w.tL, w.P0, w.pm, w.Bi0, w.Bij, w.u0, w.um, w.u0dot,
                w.umdot, w.t0dot, w.tLdot);
}

void inverseDynamic(const Robot &r, Wrapper &w) {
  ID(r, w.wF0, w.wFm, w.t0, w.tL, w.t0dot, w.tLdot, w.P0, w.pm,
     w.I0_inertialCCS, w.Im_inertialCCS, w.Bi0, w.Bij, w.tau0, w.taum);
}

void forwardDynamic(const Robot &r, Wrapper &w) {
  FD(r, w.tau0, w.taum, w.wF0, w.wFm, w.t0, w.tL, w.P0, w.pm, w.I0_inertialCCS,
     w.Im_inertialCCS, w.Bi0, w.Bij, w.u0, w.um, w.u0dot, w.umdot);
}

double stiffness = 100.0;
inline void calcJointForce(const Robot &r, Wrapper &w) {
  for (int i = 0; i < r.num_active_q; i++) {
    w.taum[i] = stiffness * (w.actuator_state[i][1] - w.qm[i]);
  }
  // w.taum = w.ctrl;
}

void limitJoint(const Robot &r, Wrapper &w) {
  for (int i = 0; i < w.qm.size(); i++) {
    w.qm[i] = std::min(std::max(w.qm[i], -0.75 * M_PI), 0.75 * M_PI);
  }
}

void step(const Robot &r, Wrapper &w) {
  kinematics(r, w);

  diffKinematics(r, w);

  velocity(r, w);

  //////////////////////////////////////////////
  // reproject interias to interial CCS
  std::vector<Eigen::Matrix4d> transforms(r.n_links_joints + 1);
  transforms[0].Identity();
  transforms[0].block<3, 3>(0, 0) = w.R0;
  transforms[0].block<3, 1>(0, 3) = w.r0;
  for (int i = 0; i < r.n_links_joints; i++) {
    transforms[i + 1].Identity();
    transforms[i + 1].block<3, 3>(0, 0) = w.RL[i];
    transforms[i + 1].block<3, 1>(0, 0) = w.rL[i];
  }
  project_inertias(w.I0m, transforms, w.base_and_link_inertias_CSS);

  w.I0_inertialCCS = w.base_and_link_inertias_CSS[0];
  std::copy(w.base_and_link_inertias_CSS.begin() + 1,
            w.base_and_link_inertias_CSS.end(), w.Im_inertialCCS.begin());
  ///////////////////////////////////////////////

  // control input
  control_callback(r, w);

  calcJointForce(r, w);

  forwardDynamic(r, w);

  // update actuator's states
  act_dyn_callback(r, w);

  // Update velocities before updating positions. The method is called
  // semi-implicit Euler which is strictly better than explicit Euler, and
  // standard in physics simulation.???
  w.u0 = w.u0 + w.u0dot * w.time_step;
  w.um = w.um + w.umdot * w.time_step;

  // update positions
  w.qm = w.qm + w.um * w.time_step;
  // limitJoint(r, w);

  Eigen::Vector3d omega_base_body_multiply_delta_t;

  Eigen::Quaterniond q_omega_delta_t;

  omega_base_body_multiply_delta_t = w.u0.head(3) * w.time_step;
  q_omega_delta_t =
      Eigen::AngleAxisd(omega_base_body_multiply_delta_t.norm(),
                        omega_base_body_multiply_delta_t.normalized());
  w.q_base = w.q_base * q_omega_delta_t;

  w.R0 = w.q_base.toRotationMatrix();

  w.r0 = w.r0 + w.u0.tail(3) * w.time_step;

  w.time += w.time_step;
}

void DynamicWrapper::init(const Robot &robot) {
  time_step = 0.001;

  time = 0.0;

  R0 = Eigen::Matrix3d::Identity();
  r0 = Eigen::Vector3d::Zero();
  qm.resize(robot.num_active_q);
  qm.setZero();

  // initialize RJ
  RJ.resize(robot.n_links_joints);
  for (std::vector<Eigen::Matrix3d>::size_type i = 0; i < RJ.size(); i++) {
    RJ[i] = Eigen::Matrix3d::Identity();
  }
  // initialize RL
  RL.resize(robot.n_links_joints);
  for (std::vector<Eigen::Matrix3d>::size_type i = 0; i < RL.size(); i++) {
    RL[i] = Eigen::Matrix3d::Identity();
  }
  // initialize rJ
  rJ.resize(robot.n_links_joints);
  for (std::vector<Eigen::Vector3d>::size_type i = 0; i < rJ.size(); i++) {
    rJ[i] = Eigen::Vector3d::Zero();
  }
  // initialize rL
  rL.resize(robot.n_links_joints);
  for (std::vector<Eigen::Vector3d>::size_type i = 0; i < rL.size(); i++) {
    rL[i] = Eigen::Vector3d::Zero();
  }
  // initialize e
  e.resize(robot.n_links_joints);
  for (std::vector<Eigen::Vector3d>::size_type i = 0; i < e.size(); i++) {
    e[i] = Eigen::Vector3d::Zero();
  }
  // initialize g
  g.resize(robot.n_links_joints);
  for (std::vector<Eigen::Vector3d>::size_type i = 0; i < g.size(); i++) {
    g[i] = Eigen::Vector3d::Zero();
  }

  Bij.resize(robot.n_links_joints, robot.n_links_joints);

  Bi0.resize(robot.n_links_joints);

  pm.resize(6, robot.n_links_joints);

  u0.setZero();
  um.resize(robot.num_active_q);
  um.setZero();

  tL.resize(robot.n_links_joints);

  wF0.setZero();
  wFm.resize(robot.n_links_joints);
  for (int i = 0; i < robot.n_links_joints; ++i) wFm[i] = Vector6d::Zero();

  I0_inertialCCS = robot.base_link.inertia;
  Im_inertialCCS.resize(robot.n_links_joints);
  for (int i = 0; i < robot.n_links_joints; i++)
    Im_inertialCCS[i] = robot.links[i].inertia;

  tau0 = Vector6d::Zero();
  taum = Eigen::VectorXd::Zero(robot.num_active_q);

  u0dot.setZero();

  ctrl = Eigen::VectorXd::Zero(robot.num_active_q);

  I0m.resize(robot.n_links_joints + 1);
  I0m[0] = robot.base_link.inertia;
  for (int i = 0; i < robot.n_links_joints; i++) {
    I0m[i + 1] = robot.links[i].inertia;
  }

  base_and_link_inertias_CSS.resize(robot.n_links_joints + 1);

  q_base.setIdentity();

  Mm_tilde.resize(robot.n_links_joints);
  for (auto &m : Mm_tilde) {
    m.setZero();
  }

  actuator_state.resize(robot.num_active_q);
  for (auto &a : actuator_state) {
    a.setZero();
  }

  H0.setZero();
  H0m.setZero();
  Hm.setZero();
}

}  // namespace mnplt