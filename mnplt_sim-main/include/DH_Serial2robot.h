#ifndef DH_Serial2robot  // Replace with a unique name for your header file
#define DH_Serial2robot

#include <eigen3/Eigen/Dense>
#include <iostream>
#include <type_traits>
#include <vector>

#include "SerialDHRobot.h"

Eigen::Matrix4d DH_Rs(DHParameters dh_para, double qm, int type);

class RobotLink {
 public:
  int id;
  int parent_joint;
  double mass;
  std::string name;
  Eigen::Matrix3d inertia;
  Eigen::Matrix4d
      transform;  // Homogeneous transformation matrix from parent joint [4x4].
};

class RobotJoint {
 public:
  int id;
  int active_q_id;  // Active joint id (if q_id=-1 indicates a fixed joint).
  int parent_link;
  int child_link;
  int type;
  std::string name;
  std::string type_name;
  Eigen::Vector3d axis;
  Eigen::Matrix4d
      transform;  // Homogeneous transformation matrix from parent link [4x4].
};

class Connectivity {
 public:
  Eigen::MatrixXd branch;
  Eigen::MatrixXd child;
  Eigen::VectorXd child_base;
};

class Robot {
 public:
  int n_links_joints;  // Number of links and joints (includes fixed joints, and
                       // excludes the base-link).
  int num_active_q;    // Number of active joints
  std::string origin;
  std::string name;
  std::vector<RobotLink> links;    // robot links
  std::vector<RobotJoint> joints;  // robot joints
  RobotLink base_link;             // Base link
  Connectivity connectivity;

  // Add any other necessary fields
  Robot() {}

  void set_name(const DH_robot &dh_robot) {
    name = "DH2robot";
    n_links_joints = dh_robot.n;
    num_active_q = 0;
    origin = "DH";
  }

  void set_base(const DH_robot &dh_robot) {
    base_link.id = -1;
    base_link.parent_joint = -1;
    base_link.mass = dh_robot.base.mass;
    base_link.name = "Base";
    base_link.inertia = dh_robot.base.inertia;
    base_link.transform = Eigen::Matrix4d::Identity();
  }

  void set_links(const DH_robot &dh_robot) {
    links.resize(n_links_joints);
    // Attention Please! after resizing the links vector, the links[0] has been
    // initialized to 0, you can not use push_back to assign first element to
    // the links[0]

    for (int i = 0; i < n_links_joints; ++i) {
      // Links
      RobotLink link;
      link.id = i;
      link.name = "L" + std::to_string(i);
      link.parent_joint = i;
      link.inertia = dh_robot.man[i].inertia;
      link.mass = dh_robot.man[i].mass;

      // Compute R and s using DH parameters
      link.transform = DH_Rs(dh_robot.man[i].DH, 0, dh_robot.man[i].type);

      Eigen::Matrix4d T_temp;
      T_temp << Eigen::Matrix3d::Identity(), dh_robot.man[i].b,
          Eigen::RowVector3d(0, 0, 0), 1;
      // NOTE: Eigen::RowVector3d(0, 0, 0) instead of Eigen::Vector3d(0, 0, 0)

      if (i == n_links_joints - 1) {
        Eigen::Matrix4d T_EE;
        T_EE << cos(dh_robot.EE.theta), -sin(dh_robot.EE.theta), 0, 0,
            sin(dh_robot.EE.theta), cos(dh_robot.EE.theta), 0, 0, 0, 0, 1,
            dh_robot.EE.d, 0, 0, 0, 1;

        link.transform = link.transform * T_EE;

        link.transform = link.transform * T_temp.inverse();
      } else {
        link.transform = link.transform * T_temp.inverse();
      }

      // push back the link
      // links.push_back(link);
      links[i] = link;
    }
  }

  void set_joints(const DH_robot &dh_robot) {
    joints.resize(n_links_joints);

    for (int i = 0; i < n_links_joints; ++i) {
      // joints
      RobotJoint joint;
      joint.id = i;
      joint.name = "J" + std::to_string(i);
      joint.type = dh_robot.man[i].type;

      if (joint.type) {
        joint.active_q_id = i;
        num_active_q++;
      } else {
        joint.active_q_id = -1;
      }

      joint.parent_link = (i - 1);

      joint.child_link = i;

      // joint axis
      joint.axis = Eigen::Vector3d(0, 0, 1);

      if (i == 0) {
        joint.transform = dh_robot.base.T_L0_J1;
      } else {
        joint.transform << Eigen::Matrix3d::Identity(), dh_robot.man[i - 1].b,
            Eigen::RowVector3d(0, 0, 0), 1;
      }

      // joints.push_back(joint);
      joints[i] = joint;
      // print joints[i].parent_link
      std::cout << "joints[" << i << "].parent_link: " << joints[i].parent_link
                << std::endl;
    }
  }

  void set_connectivity() {
    // Branch connectivity map.
    // This is a [nxn] lower triangular matrix.
    // If the i,j element is 1 it means that the ith and jth link are on the
    // same branch.
    connectivity.branch = Eigen::MatrixXd::Zero(n_links_joints, n_links_joints);

    // A [nxn] matrix. If the i,j element is 1, then the ith link is a child of
    // the jth link.
    connectivity.child = Eigen::MatrixXd::Zero(n_links_joints, n_links_joints);

    //  A [nx1] matrix. If the ith element is 1, the ith link is connected to
    //  the base-link.
    connectivity.child_base = Eigen::VectorXd::Zero(n_links_joints);

    int last_parent_link;
    for (int i = n_links_joints - 1; i >= 0; --i) {
      last_parent_link = i;
      connectivity.branch(i, i) = 1;

      while (true) {
        int parent_link =
            joints[links[last_parent_link].parent_joint].parent_link;

        if (parent_link == -1) {
          break;
        }

        connectivity.branch(i, parent_link) = 1;
        last_parent_link = parent_link;
      }
    }

    int parent_link;
    for (int i = n_links_joints - 1; i >= 0; --i) {
      parent_link = joints[links[i].parent_joint].parent_link;

      if (parent_link != -1) {
        connectivity.child(i, parent_link) = 1;
      } else {
        connectivity.child_base(i) = 1;
      }
    }
  }

  void print_info() {
    std::cout << "robot name: " << name << std::endl;
    std::cout << "robot n_links_joints: " << n_links_joints << std::endl;
    std::cout << "robot num_active_q: " << num_active_q << std::endl;
    std::cout << "robot base_link name: " << base_link.name << std::endl;
    std::cout << "robot base_link mass: " << base_link.mass << std::endl;
    std::cout << "robot base_link inertia: " << std::endl;
    std::cout << base_link.inertia << std::endl;

    std::cout << "robot joints: " << std::endl;
    for (int i = 0; i < n_links_joints; i++) {
      std::cout << "joint id: " << joints[i].id << std::endl;
      std::cout << "joint name: " << joints[i].name << std::endl;
      std::cout << "joint type: " << joints[i].type << std::endl;
      std::cout << "joint active_q_id: " << joints[i].active_q_id << std::endl;
      std::cout << "joint parent_link: " << joints[i].parent_link << std::endl;
      std::cout << "joint child_link: " << joints[i].child_link << std::endl;
      std::cout << "joint axis: " << std::endl;
      std::cout << joints[i].axis << std::endl;
      std::cout << "joint transform: " << std::endl;
      std::cout << joints[i].transform << std::endl;
      std::cout << std::endl;
    }

    // links
    std::cout << "robot links: " << std::endl;
    for (int i = 0; i < n_links_joints; i++) {
      std::cout << "link id: " << links[i].id << std::endl;
      std::cout << "link parent_joint: " << links[i].parent_joint << std::endl;
      std::cout << "link transform: " << std::endl;
      std::cout << links[i].transform << std::endl;
      std::cout << "link mass: " << links[i].mass << std::endl;
      std::cout << "link inertia: " << std::endl;
      std::cout << links[i].inertia << std::endl;
      std::cout << std::endl;
    }
  }
};

#endif  // DH_Serial2robot