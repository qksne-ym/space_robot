#include "urdf2robot.h"

Eigen::Matrix4d DH_Rs(DHParameters dh_para, double qm, int type)

//  This function computes the rotation matrix R and the translation vector s between two joints given their Denavit-Hartenber (DH) parameters.
//
//  Inputs:
//    DH -> Denavit-Hartenberg parameters.
//        DH.d -> Distance between joint origins along the joint z-axis.
//        DH.theta -> Rotation between x-axis along the joint z-axis.
//        DH.alpha -> Rotation between z-axis along the (x+1)-axis.
//        DH.a -> Distance between the common normal between the z-axis, along the (x+1)-axis.
//    qm -> Joint variable.
//    type -> type==0 for revolute joint or type==1 for prismatic joints.
//
//  Outputs:
//    R -> Rotation 3x3 matrix.
//    s -> Translation 3x1 vector.

{
    Eigen::Matrix3d R;
    Eigen::Vector3d s;
    double theta, d;

    if (type == 0)
    {
        theta = dh_para.theta + qm;
        d = d;
    }
    else
    {
        theta = dh_para.theta;
        d = dh_para.d + qm;
    }
    R << cos(theta), -sin(theta) * cos(dh_para.alpha), sin(theta) * sin(dh_para.alpha),
        sin(theta), cos(theta) * cos(dh_para.alpha), -cos(theta) * sin(dh_para.alpha),
        0, sin(dh_para.alpha), cos(dh_para.alpha);

    s << dh_para.a * cos(theta), dh_para.a * sin(theta), d;

    Eigen::Matrix4d T;
    T << R, s, 0, 0, 0, 1;

    return T;
}
