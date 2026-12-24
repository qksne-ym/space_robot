#include "urdf2robot.h"


Eigen::Quaterniond quaternion_derivative(Eigen::Quaterniond quaternion, Eigen::Vector3d angular_velocity)
// the angular velocity is expressed in the body frame
{
    Eigen::Quaterniond quaternion_derivative;
    
    quaternion_derivative.w() = 0.5 * (-quaternion.x() * angular_velocity.x() - quaternion.y() * angular_velocity.y() - quaternion.z() * angular_velocity.z());
    quaternion_derivative.x() = 0.5 * (quaternion.w() * angular_velocity.x() + quaternion.y() * angular_velocity.z() - quaternion.z() * angular_velocity.y());
    quaternion_derivative.y() = 0.5 * (quaternion.w() * angular_velocity.y() - quaternion.x() * angular_velocity.z() + quaternion.z() * angular_velocity.x());
    quaternion_derivative.z() = 0.5 * (quaternion.w() * angular_velocity.z() + quaternion.x() * angular_velocity.y() - quaternion.y() * angular_velocity.x());

    return quaternion_derivative;

}

