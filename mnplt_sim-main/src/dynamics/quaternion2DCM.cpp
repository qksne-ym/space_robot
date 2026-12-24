#include "urdf2robot.h"


Eigen::Matrix3d quaternion2DCM(Eigen::Quaterniond quaternion) 
// maybe useless in this project

{
    Eigen::Matrix3d rotation_matrix = quaternion.toRotationMatrix();
    return rotation_matrix;
}