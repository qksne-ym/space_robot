#include "urdf2robot.h"

void DiffKinematics(
    const Robot &robot,
    const Eigen::Matrix<double, 3, 3> &R0,
    const Eigen::Matrix<double, 3, 1> &r0,
    const std::vector<Eigen::Matrix<double, 3, 1>> &rL,
    const std::vector<Eigen::Matrix<double, 3, 1>> &e,
    const std::vector<Eigen::Matrix<double, 3, 1>> &g,
    Eigen::Matrix<Eigen::Matrix<double, 6, 6>, Eigen::Dynamic, Eigen::Dynamic> &Bij,
    std::vector<Eigen::Matrix<double, 6, 6>> &Bi0,
    Eigen::Matrix<double, 6, 6> &P0,
    Eigen::MatrixXd &pm)

//  Computes the differential kinematics of the multibody system.
//
//  :parameters:
//    * R0 -- Rotation matrix from the base-link CCS to the inertial CCS -- [3x3].
//    * r0 -- Position of the base-link center-of-mass with respect to the origin of the inertial frame, projected in the inertial CCS -- [3x1].
//    * rL -- Positions of the links, projected in the inertial CCS -- as a vector of Vector3d.
//    * e -- Joint rotation/sliding axes, projected in the inertial CCS -- as a vector of Vector3d.
//    * g -- Vector from the origin of the ith joint CCS to the origin of the ith link CCS, projected in the inertial CCS -- as a vector of Vector3d.
//
//  :return:
//    * Bij -- Twist-propagation matrix (for manipulator i>0 and j>0) -- as a matrix, of which each element is a [6x6] matrix.
//    * Bi0 -- Twist-propagation matrix， (for manipulator i>0 and j=0) -- as a vector of [6x6] matrices.
//    * P0 -- Base-link twist-propagation "vector" -- as a [6x6] matrix.
//    * pm -- Manipulator twist-propagation "vector" -- as a [6xn] matrix.
//

{
    // Number of links
    int n = robot.n_links_joints;

    for (int j = 0; j < n; j++)
    {
        for (int i = 0; i < n; i++)
        {
            if (robot.connectivity.branch(i, j) == 1) // if Links are in the same branch
            {
                Bij(i, j).block<3, 3>(0, 0) = Eigen::Matrix<double, 3, 3>::Identity();

                Bij(i, j).block<3, 3>(0, 3) = Eigen::Matrix<double, 3, 3>::Zero();

                Bij(i, j).block<3, 3>(3, 0) = SkewSym(rL[j] - rL[i]);

                Bij(i, j).block<3, 3>(3, 3) = Eigen::Matrix<double, 3, 3>::Identity();
            }
            else // Links are not in the same branch
            {
                Bij(i, j) = Eigen::Matrix<double, 6, 6>::Zero();
            }
        }
    }

    for (int i = 0; i < n; i++)
    {
        Bi0[i].block<3, 3>(0, 0) = Eigen::Matrix<double, 3, 3>::Identity();
        Bi0[i].block<3, 3>(0, 3) = Eigen::Matrix<double, 3, 3>::Zero();
        Bi0[i].block<3, 3>(3, 0) = SkewSym(r0 - rL[i]);
        Bi0[i].block<3, 3>(3, 3) = Eigen::Matrix<double, 3, 3>::Identity();

        if (robot.joints[i].type == 1)
        {
            // Revolute joint
            pm.col(i).head(3) = e[i];
            pm.col(i).tail(3) = e[i].cross(g[i]);
        }
        else if (robot.joints[i].type == 2)
        {
            // Prismatic joint
            pm.col(i).head(3) = Eigen::Matrix<double, 3, 1>::Zero();
            pm.col(i).tail(3) = e.at(i);
        }
        else if (robot.joints[i].type == 0)
        {
            // Fixed joint
            pm.col(i) = Eigen::VectorXd::Zero(6);
        }
    }

    // Base-link twist-propagation vector
    P0.topLeftCorner(3, 3) = R0;
    P0.bottomRightCorner(3, 3) = Eigen::Matrix<double, 3, 3>::Identity();
    P0.topRightCorner(3, 3) = Eigen::Matrix<double, 3, 3>::Zero();
    P0.bottomLeftCorner(3, 3) = Eigen::Matrix<double, 3, 3>::Zero();
}
