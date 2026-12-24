#include "urdf2robot.h"

Eigen::Quaterniond euler2qua(Eigen::Vector3d euler_angles)
{
    // Convert Euler angles RPY(ZYX) to quaternion, euler_angles(roll,pitch,yaw)
    Eigen::Quaterniond quaternion;

    Eigen::AngleAxisd rollAngle(Eigen::AngleAxisd(euler_angles(0), Eigen::Vector3d::UnitX()));
    Eigen::AngleAxisd pitchAngle(Eigen::AngleAxisd(euler_angles(1), Eigen::Vector3d::UnitY()));
    Eigen::AngleAxisd yawAngle(Eigen::AngleAxisd(euler_angles(2), Eigen::Vector3d::UnitZ()));

    quaternion = yawAngle * pitchAngle * rollAngle;

    return quaternion;
}