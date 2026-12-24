#ifndef URDF2ROBOT_H
#define URDF2ROBOT_H

#include <cmath>
#include <eigen3/Eigen/Core>
#include <eigen3/Eigen/Dense>
#include <eigen3/Eigen/Geometry>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "DH_Serial2robot.h"
#include "tinyxml2.h"

struct Link {
  double mass;
  std::string name = "";
  Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();
  Eigen::Matrix3d inertia;
  std::string parent_joint = "";
  std::vector<std::string> child_joint;
};

struct Joint {
  std::string name = "";
  std::string type_name = "";
  int type;
  Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();
  Eigen::Vector3d axis;
  std::string parent_link = "";
  std::string child_link = "";
};

struct RobotKeys {
  std::map<std::string, int> link_id;
  std::map<std::string, int> joint_id;
  std::map<std::string, int> active_q_id;
};

void load_serialDHrobot(Variables &variables, Robot &robot);

void load_serial_urdfrobot(std::string filename, Variables &variables,
                           Robot &robot);

void urdf2robot(std::string your_robot_file, bool verbose_flag, Robot &robot);

Eigen::Matrix3d Euler_DCM(const Eigen::Vector3d &axis, double angle);

Eigen::Quaterniond euler2qua(Eigen::Vector3d euler_angles);

Eigen::Quaterniond quaternion_derivative(Eigen::Quaterniond quaternion,
                                         Eigen::Vector3d angular_velocity);

Eigen::MatrixXd pinv_eigen_based(const Eigen::MatrixXd &origin,
                                 const float er = 0);

Eigen::Matrix3d exp_SO3(const Eigen::Vector3d &w);

Eigen::Matrix3d SkewSym(const Eigen::Vector3d &v);

Matrix6d Transpose(const Matrix6d &mat);

void Kinematics(const Robot &robot, const Eigen::Matrix3d &R0,
                const Eigen::Vector3d &r0, const Eigen::VectorXd &qm,
                std::vector<Eigen::Matrix3d> &RJ,
                std::vector<Eigen::Matrix3d> &RL,
                std::vector<Eigen::Vector3d> &rJ,
                std::vector<Eigen::Vector3d> &rL,
                std::vector<Eigen::Vector3d> &e,
                std::vector<Eigen::Vector3d> &g);

void DiffKinematics(
    const Robot &robot, const Eigen::Matrix3d &R0, const Eigen::Vector3d &r0,
    const std::vector<Eigen::Vector3d> &rL,
    const std::vector<Eigen::Vector3d> &e,
    const std::vector<Eigen::Vector3d> &g,
    Eigen::Matrix<Matrix6d, Eigen::Dynamic, Eigen::Dynamic> &Bij,
    std::vector<Matrix6d> &Bi0, Matrix6d &P0, Eigen::MatrixXd &pm);

void Velocities(
    const Robot &robot, const std::vector<Matrix6d> &Bi0,
    const Eigen::Matrix<Matrix6d, Eigen::Dynamic, Eigen::Dynamic> &Bij,
    const Matrix6d &P0, const Eigen::MatrixXd &pm, const Vector6d &u0,
    const Eigen::VectorXd &um, Vector6d &t0, std::vector<Vector6d> &tL);

void Jacob(const Robot &robot, const Eigen::Vector3d &rp,
           const Eigen::Vector3d &r0, const std::vector<Eigen::Vector3d> &rL,
           const Matrix6d &P0, const Eigen::MatrixXd &pm, int i, Matrix6d &J0,
           Eigen::MatrixXd &Jm);

void NOC(const Robot &robot, const Eigen::Vector3d &r0,
         const std::vector<Eigen::Vector3d> &rL, const Matrix6d &P0,
         const Eigen::MatrixXd &pm, Eigen::MatrixXd &NOC_matrix);

Eigen::Matrix3d project_inertia(Eigen::Matrix3d inertia,
                                Eigen::Matrix4d transform);

void project_inertias(const std::vector<Eigen::Matrix3d> &link_inertias,
                      const std::vector<Eigen::Matrix4d> &link_transforms,
                      std::vector<Eigen::Matrix3d> &projected_inertias);

void MCB(const Robot &robot, const Eigen::Matrix3d &inertia_base,
         const std::vector<Eigen::Matrix3d> &projected_inertias,
         const Eigen::Matrix<Matrix6d, Eigen::Dynamic, Eigen::Dynamic> &Bij,
         const std::vector<Matrix6d> &Bi0, Matrix6d &M0_tilde,
         std::vector<Matrix6d> &Mm_tilde);

void GIM(const Robot &robot, const Matrix6d &M0_tilde,
         const std::vector<Matrix6d> &Mm_tilde,
         const Eigen::Matrix<Matrix6d, Eigen::Dynamic, Eigen::Dynamic> &Bij,
         const std::vector<Matrix6d> &Bi0, const Matrix6d &P0,
         const Eigen::MatrixXd &pm, Matrix6d &H0, Eigen::MatrixXd &H0m,
         Eigen::MatrixXd &Hm);

void CIM(const Robot &robot, Vector6d &t0, std::vector<Vector6d> &tL,
         const Eigen::Matrix3d &I0, const std::vector<Eigen::Matrix3d> &Im,
         Matrix6d &M0_tilde, std::vector<Matrix6d> &Mm_tilde,
         const Eigen::Matrix<Matrix6d, Eigen::Dynamic, Eigen::Dynamic> &Bij,
         const std::vector<Matrix6d> &Bi0, const Matrix6d &P0,
         const Eigen::MatrixXd &pm, Matrix6d &C0, Eigen::MatrixXd &C0m,
         Eigen::MatrixXd &Cm0, Eigen::MatrixXd &Cm);

void GIM_NOC(const Robot &robot, const Eigen::MatrixXd &NOC_matrix,
             const Eigen::Matrix3d &I0, const std::vector<Eigen::Matrix3d> &Im,
             Eigen::MatrixXd &H);

void Jacobdot(const Robot &robot, const Eigen::Vector3d &rp, const Vector6d &tp,
              const Eigen::Vector3d &r0, const Vector6d &t0,
              const std::vector<Eigen::Vector3d> &rL,
              const std::vector<Vector6d> &tL, const Matrix6d &P0,
              const Eigen::MatrixXd &pm, int i, Matrix6d &J0dot,
              Eigen::MatrixXd &Jmdot);

void NOCdot(const Robot &robot, const Eigen::Vector3d &r0, const Vector6d &t0,
            const std::vector<Eigen::Vector3d> &rL,
            const std::vector<Vector6d> &tL, const Matrix6d &P0,
            const Eigen::MatrixXd &pm, Eigen::MatrixXd &NOCdot_matrix);

void CIM_NOC(const Robot &robot, const Eigen::MatrixXd &NOC_matrix,
             const Eigen::MatrixXd &NOCdot_matrix, const Vector6d &t0,
             const std::vector<Vector6d> &tL, const Eigen::Matrix3d &I0,
             const std::vector<Eigen::Matrix3d> &Im, Eigen::MatrixXd &C);

void Accelerations(
    const Robot &robot, const Vector6d &t0, const std::vector<Vector6d> &tL,
    const Matrix6d &P0, const Eigen::MatrixXd &pm,
    const std::vector<Matrix6d> &Bi0,
    const Eigen::Matrix<Matrix6d, Eigen::Dynamic, Eigen::Dynamic> &Bij,
    const Vector6d &u0, const Eigen::VectorXd &um, const Vector6d &u0dot,
    const Eigen::VectorXd &umdot, Vector6d &t0dot,
    std::vector<Vector6d> &tLdot);

void ID(const Robot &robot, const Vector6d &wF0,
        const std::vector<Vector6d> &wFm, const Vector6d &t0,
        const std::vector<Vector6d> &tL, const Vector6d &t0dot,
        const std::vector<Vector6d> &tLdot, const Matrix6d &P0,
        const Eigen::MatrixXd &pm, const Eigen::Matrix3d &I0,
        const std::vector<Eigen::Matrix3d> &Im,
        const std::vector<Matrix6d> &Bi0,
        const Eigen::Matrix<Matrix6d, Eigen::Dynamic, Eigen::Dynamic> &Bij,
        Vector6d &tau0, Eigen::VectorXd &taum);

void Floating_ID(
    const Robot &robot, const Vector6d &wF0, const std::vector<Vector6d> &wFm,
    const std::vector<Matrix6d> &Mm_tilde, const Matrix6d &H0,
    const Vector6d &t0, const std::vector<Vector6d> &tL, const Matrix6d &P0,
    const Eigen::MatrixXd &pm, const Eigen::Matrix3d &I0,
    const std::vector<Eigen::Matrix3d> &Im, const std::vector<Matrix6d> &Bi0,
    const Eigen::Matrix<Matrix6d, Eigen::Dynamic, Eigen::Dynamic> &Bij,
    const Vector6d &u0, const Eigen::VectorXd &um, const Eigen::VectorXd &umdot,
    Vector6d &u0dot, Eigen::VectorXd &taum);

void FD(const Robot &robot, const Vector6d &tau0, const Eigen::VectorXd &taum,
        const Vector6d &wF0, const std::vector<Vector6d> &wFm,
        const Vector6d &t0, const std::vector<Vector6d> &tL, const Matrix6d &P0,
        const Eigen::MatrixXd &pm, const Eigen::Matrix3d &I0,
        const std::vector<Eigen::Matrix3d> &Im,
        const std::vector<Matrix6d> &Bi0,
        const Eigen::Matrix<Matrix6d, Eigen::Dynamic, Eigen::Dynamic> &Bij,
        const Vector6d &u0, const Eigen::VectorXd &um, Vector6d &u0dot,
        Eigen::VectorXd &umdot);

Eigen::Vector3d center_of_mass(const Robot &robot,
                               const Eigen::Vector3d &r_base,
                               const std::vector<Eigen::Vector3d> &r_links);

class ProgressBar {
 public:
  // ProgressBar(const char finish = '#', const char unfini = '.')  // default constructor
  //     : _flags("-\\|/"),
  //       _finish(finish),
  //       _progress_str(100, unfini),
  //       _cur_progress(0) {}

  // ProgressBar()  // default constructor
  //     : _flags("-\\|/"),
  //       _finish('#'),
  //       _progress_str(100, '.'),
  //       _cur_progress(0) {}

  ProgressBar()  // default constructor
  {
    _flags = "-\\|/";
    _finish = '#';
    _progress_str = std::string(100, '.');
    _cur_progress = 0;
  }

  void print_bar(const ushort n) {
    if (_cur_progress != 0 && n <= _cur_progress) {
      std::cerr << "\e[31merror\e[m: n(" << n
                << ") should > _cur_progress("
                << _cur_progress << ")" << std::endl;
      return;
    }
    for (ushort i = _cur_progress; i < n; i++) {
      _progress_str[i] = _finish;
    }
    _cur_progress = n;
    std::string f, p;
    if (n == 100) {
      f = "\e[1;32mOK\e[m";
      p = "\e[1;32m100%\e[m";
    } else {
      f = _flags[n % 4];
      p = std::to_string(n) + '%';
    }
    std::cout << std::unitbuf
              << '[' << f << ']'
              << '[' << _progress_str << ']'
              << '[' << p << "]" << '\r';
    if (n >= 100) {
      std::cout << std::endl;
    }
  }

 private:
  std::string _flags;
  std::string _progress_str;
  ushort _cur_progress;
  char _finish;
};

#endif
