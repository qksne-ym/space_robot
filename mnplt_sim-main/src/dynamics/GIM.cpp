#include "urdf2robot.h"

void GIM(
    const Robot &robot,
    const Eigen::Matrix<double, 6, 6> &M0_tilde,
    const std::vector<Eigen::Matrix<double, 6, 6>> &Mm_tilde,
    const Eigen::Matrix<Eigen::Matrix<double, 6, 6>, Eigen::Dynamic, Eigen::Dynamic> &Bij,
    const std::vector<Eigen::Matrix<double, 6, 6>> &Bi0,
    const Eigen::Matrix<double, 6, 6> &P0,
    const Eigen::MatrixXd &pm,
    Eigen::Matrix<double, 6, 6> &H0,
    Eigen::MatrixXd &H0m,
    Eigen::MatrixXd &Hm)

//  Computes the Generalized Inertia Matrix (GIM) H of the multibody vehicle.
//
//  This function uses a recursive algorithm.
//
//  [H0, H0m, Hm] = GIM(M0_tilde,Mm_tilde,Bij,Bi0,P0,pm,robot)
//
//  :parameters:
//    * M0_tilde -- Base-link mass composite body matrix -- as a [6x6] matrix .
//    * Mm_tilde -- Manipulator mass composite body matrix -- as a [6x6xn] matrix.
//    * Bij -- Twist-propagation matrix (for manipulator i>0 and j>0) -- as a [6x6xn] matrix.
//    * Bi0 -- Twist-propagation matrix (for i>0 and j=0) -- as a [6x6xn] matrix.
//    * P0 -- Base-link twist-propagation "vector" -- as a [6x6] matrix.
//    * pm -- Manipulator twist-propagation "vector" -- as a [6xn] matrix.
//    * robot -- Robot model (see :doc:`/Tutorial_Robot`).
//
//  :return:
//    * H0 -- Base-link inertia matrix -- as a [6x6] matrix.
//    * H0m -- Base-link -- manipulator coupling inertia matrix -- as a [6xn_q] matrix.
//    * Hm -- Manipulator inertia matrix -- as a [n_qxn_q] matrix.
//
//  To obtain the full generalized inertia matrix H:
//
//    %Compute H
//    [H0, H0m, Hm] = GIM(M0_tilde,Mm_tilde,Bij,Bi0,P0,pm,robot);
//    H=[H0,H0m;H0m';Hm];
//

{
    // Number of links and joints
    int n = robot.n_links_joints;

    int n_q = robot.num_active_q;

    // Base-link inertia matrix
    H0 = P0.transpose() * M0_tilde * P0;

    // Pre-allocate Hm, set to zero. note that the Hm is a symmetric matrix
    Hm.setZero(n_q, n_q);

    // Manipulator inertia matrix Hm
    // refers to formula (24)

    for (int j = 0; j < n; ++j)
    {
        for (int i = j; i < n; ++i)
        {
            if (robot.joints[i].type != 0 && robot.joints[j].type != 0)
            {
                Hm(robot.joints[i].active_q_id, robot.joints[j].active_q_id) =
                    pm.col(i).transpose() * Mm_tilde[i] * Bij(i, j) * pm.col(j);

                Hm(robot.joints[j].active_q_id, robot.joints[i].active_q_id) =
                    Hm(robot.joints[i].active_q_id, robot.joints[j].active_q_id);
            }
        }
    }

    // Pre-allocate H0m, set to zero
    H0m.setZero(6, n_q);

    // coupling inertia matrix H0m

    for (int i = 0; i < n; ++i)
    {
        if (robot.joints[i].type != 0)
        {
            H0m.col(robot.joints[i].active_q_id) = (pm.col(i).transpose() * Mm_tilde[i] * Bi0[i] * P0).transpose();
        }
    }
}