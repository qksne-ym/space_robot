#include "urdf2robot.h"

Eigen::Matrix3d Euler_DCM(const Eigen::Vector3d &axis, double angle)
// get the DCM from the axis and angle

{
    Eigen::Quaterniond quaternion;

    quaternion = Eigen::AngleAxisd(angle, axis);

    Eigen::Matrix3d dcm = quaternion.toRotationMatrix();

    return dcm.transpose();
}
