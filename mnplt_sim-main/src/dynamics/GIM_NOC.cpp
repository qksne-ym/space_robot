#include "urdf2robot.h"

void GIM_NOC(
    const Robot &robot,
    const Eigen::MatrixXd &NOC_matrix,
    const Eigen::Matrix<double, 3, 3> &I0,
    const std::vector<Eigen::Matrix<double, 3, 3>> &Im,
    Eigen::MatrixXd &H)

//  Computes the Generalized Inertia Matrix (GIM) H of the multibody vehicle.
//
//  This function is LESS EFFICENT that the `GIM` function, as it doesn't use the recursive algorithms.
//
//  [H]=GIM_NOC(N,I0,Im,robot)
//
//  :parameters:
//    * NOC_matrix -- Natural Orthogonal Complement (NOC) matrix -- a [(6+6*n)x(6+n_q)] matrix.
//    * I0 -- Base-link inertia matrix, projected in the inertial CCS -- as a [3x3] matrix.
//    * Im -- Links inertia matrices, projected in the inertial CCS -- as a [3x3xn] matrix.
//    * robot -- Robot model (see :doc:`/Tutorial_Robot`).
//
//  :return:
//
//    * H -- Generalized Inertia Matrix -- as a [(6+n_q)x(6+n_q)] matrix.
//

{
    // --- generalized mass matrix M ---
    // Pre-allocate M
    int n = robot.n_links_joints;

    Eigen::MatrixXd M(6 + 6 * n, 6 + 6 * n);

    // initialize M to zero
    M.setZero();

    // base contribution
    M.block(0, 0, 6, 6) << I0, Eigen::Matrix<double, 3, 3>::Zero(),
        Eigen::Matrix<double, 3, 3>::Zero(), robot.base_link.mass * Eigen::Matrix<double, 3, 3>::Identity();

    // manipulator contribution
    for (int i = 0; i < n; ++i)
    {
        M.block(6 + 6 * i, 6 + 6 * i, 6, 6) << Im[i], Eigen::Matrix<double, 3, 3>::Zero(),
            Eigen::Matrix<double, 3, 3>::Zero(), robot.links[i].mass * Eigen::Matrix<double, 3, 3>::Identity();
    }

    // --- generalized inertia matrix H ---
    H = NOC_matrix.transpose() * M * NOC_matrix;
}