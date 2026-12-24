#pragma once

#ifdef SIM_USE_ROS

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2_ros/transform_broadcaster.h"

#endif

#include "urdf2robot.h"

namespace mnplt {
struct DynamicWrapper {
  // simulate time
  double time;

  // Rotation matrix from the base-link CCS to the inertial CCS
  Eigen::Matrix3d R0;

  // Position of the base-link center-of-mass with respect to the origin of the
  // inertial frame, projected in the inertial CCS
  Eigen::Vector3d r0;

  // Displacements of the active joints, in radian, not in degree unit
  Eigen::VectorXd qm;

  // Joints CCS 3x3 rotation matrices with respect to the inertial CCS
  std::vector<Eigen::Matrix3d> RJ;

  // Links CCS 3x3 rotation matrices with respect to the inertial CCS
  std::vector<Eigen::Matrix3d> RL;

  // Positions of the joints, projected in the inertial CCS
  std::vector<Eigen::Vector3d> rJ;

  // Positions of the links, projected in the inertial CCS
  std::vector<Eigen::Vector3d> rL;

  // Joint rotation/sliding axes, projected in the inertial CCS
  std::vector<Eigen::Vector3d> e;

  // Vector from the origin of the ith joint CCS to the origin of the ith link
  // CCS, projected in the inertial CCS
  std::vector<Eigen::Vector3d> g;

  // Twist-propagation matrix (for manipulator i>0 and j>0)
  Eigen::Matrix<Matrix6d, Eigen::Dynamic, Eigen::Dynamic> Bij;

  // Twist-propagation matrix， (for manipulator i>0 and j=0)
  std::vector<Matrix6d> Bi0;

  // Base-link twist-propagation "vector" [6x6]
  Matrix6d P0;

  // Manipulator twist-propagation "vector" [6xn]
  Eigen::MatrixXd pm;

  // Base-link velocities [omega rdot]^T
  Vector6d u0;
  // Joint velocities [n_q x 1].
  Eigen::VectorXd um;
  Vector6d t0;
  std::vector<Vector6d> tL;
  Vector6d u0dot;
  Eigen::VectorXd umdot;
  Vector6d t0dot;
  std::vector<Vector6d> tLdot;
  Vector6d tau0;
  // Joint forces/torques [n_qx1]
  Eigen::VectorXd taum;
  Vector6d wF0;
  std::vector<Vector6d> wFm;
  Eigen::Matrix3d I0_inertialCCS;
  std::vector<Eigen::Matrix3d> Im_inertialCCS;

  Eigen::VectorXd ctrl;

  std::vector<Eigen::Matrix3d> I0m;
  std::vector<Eigen::Matrix3d> base_and_link_inertias_CSS;
  Eigen::Quaterniond q_base;

  Matrix6d M0_tilde;
  std::vector<Matrix6d> Mm_tilde;

  Matrix6d H0;
  Eigen::MatrixXd H0m;
  Eigen::MatrixXd Hm;

  // simulate time step
  double time_step;

  std::vector<Eigen::Vector2d> actuator_state;

  void init(const Robot& robot);
};

using Wrapper = DynamicWrapper;
using DynData = Wrapper;

/**
 * @brief Computes the kinematics -- positions and orientations -- of the
 * multibody system.
 * [RJ,RL,rJ,rL,e,g] = kinematics(robot,R0,r0,qm)
 * @param[in] r             My Param doc
 * @param[in] w             My Param doc
 * @author nomolo (huangnomolo@gmail.com)
 */
void kinematics(const Robot& r, Wrapper& w);

/**
 * @brief Computes the differential kinematics of the multibody system.
 * [Bij,Bi0,P0,pm] = diffKinematics(robot,R0,r0,rL,e,g)
 * @param[in] r             My Param doc
 * @param[in] w             My Param doc
 * @author nomolo (huangnomolo@gmail.com)
 */
void diffKinematics(const Robot& r, Wrapper& w);

void velocity(const Robot& r, Wrapper& w);

void acceleration(const Robot& r, Wrapper& w);

void inverseDynamic(const Robot& r, Wrapper& w);

void forwardDynamic(const Robot& r, Wrapper& w);

inline void calcJointForce(const Robot& r, Wrapper& w);

void step(const Robot& r, Wrapper& w);

extern void (*control_callback)(const Robot& r, Wrapper& w);
extern void (*act_dyn_callback)(const Robot& r, Wrapper& w);

#ifdef SIM_USE_ROS

class JointStatePublisher : public rclcpp::Node {
 private:
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr pub_ptr_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;

 public:
  JointStatePublisher() : Node("joint_state_publisher") {
    pub_ptr_ =
        create_publisher<sensor_msgs::msg::JointState>("joint_states", 50);
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
  }

  void publish(const Robot& r, const mnplt::Wrapper& w) {
    geometry_msgs::msg::TransformStamped t;

    t.header.stamp = this->get_clock()->now();
    t.header.frame_id = "world";
    t.child_frame_id = "base_link";

    t.transform.translation.x = w.r0(0);
    t.transform.translation.y = w.r0(1);
    t.transform.translation.z = w.r0(2);

    t.transform.rotation.x = w.q_base.x();
    t.transform.rotation.y = w.q_base.y();
    t.transform.rotation.z = w.q_base.z();
    t.transform.rotation.w = w.q_base.w();

    // Send the transformation
    tf_broadcaster_->sendTransform(t);

    sensor_msgs::msg::JointState js;
    js.header.stamp = this->get_clock()->now();
    for (auto& joint : r.joints) {
      if (joint.type != 0) js.name.push_back(joint.name);
    }
    for (auto& q : w.qm) {
      js.position.push_back(q);
    }
    pub_ptr_->publish(js);
  }
};

#endif

}  // namespace mnplt