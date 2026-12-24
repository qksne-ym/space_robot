#include "urdf2robot.h"

Eigen::Matrix3d exp_SO3(const Eigen::Vector3d &w)
{
    Eigen::Matrix3d R;
    double theta = w.norm();
    if (theta < 1e-6)
    {
        R = Eigen::Matrix3d::Identity();
    }
    else
    {
        Eigen::Vector3d k = w / theta;
        Eigen::Matrix3d K = SkewSym(k);
        R = Eigen::Matrix3d::Identity() + sin(theta) * K + (1 - cos(theta)) * K * K;
    }
    return R;
}