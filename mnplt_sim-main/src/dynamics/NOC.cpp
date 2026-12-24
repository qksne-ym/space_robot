#include "urdf2robot.h"

void Jacob(
    const Robot &robot,
    const Eigen::Matrix<double, 3, 1> &rp,
    const Eigen::Matrix<double, 3, 1> &r0,
    const std::vector<Eigen::Matrix<double, 3, 1>> &rL,
    const Eigen::Matrix<double, 6, 6> &P0,
    const Eigen::MatrixXd &pm,
    const int i,
    Eigen::Matrix<double, 6, 6> &J0,
    Eigen::MatrixXd &Jm);

void NOC(
    const Robot &robot,
    const Eigen::Matrix<double, 3, 1> &r0,
    const std::vector<Eigen::Matrix<double, 3, 1>> &rL,
    const Eigen::Matrix<double, 6, 6> &P0,
    const Eigen::MatrixXd &pm,
    Eigen::MatrixXd &NOC_matrix)
// Computes the Natural Orthogonal Complement (NOC) matrix.
// :parameters:
//   * r0 -- Position of the base-link, projected in the inertial CCS -- [3x1].
//   * rL -- Positions of the links, projected in the inertial CCS -- as a vector of [3x1] matrices.
//   * P0 -- Base-link twist-propagation "vector" -- as a [6x6] matrix.  P0 = [R0, 0; 0, I3]
//   * pm -- Manipulator twist-propagation "vector" -- as a [6xn] matrix.
//   * robot -- Robot model (see :doc:`/Tutorial_Robot`).
//
// :return:
//   * N -- Natural Orthogonal Complement (NOC) matrix -- a [(6 + 6 * n) x (6 + num_active_q)] matrix.
//
{
    // resize and set to zero
    int n = robot.n_links_joints;

    NOC_matrix.resize(6 + 6 * n, 6 + robot.num_active_q);

    // Base-link contribution
    NOC_matrix.block(0, 0, 6, 6 + robot.num_active_q) << P0, Eigen::MatrixXd::Zero(6, robot.num_active_q);

    // Manipulator contribution
    Eigen::Matrix<double, 6, 6> J0i;
    Eigen::MatrixXd Jmi;

    // note! resize Jmi
    Jmi.resize(6, robot.num_active_q);

    for (int i = 0; i < n; ++i)
    {
        // Call Jacob to compute Jacobian
        Jacob(robot, rL[i], r0, rL, P0, pm, i, J0i, Jmi);

        // Append Jacobian to the NOC
        NOC_matrix.block(6 + 6 * i, 0, 6, 6 + robot.num_active_q) << J0i, Jmi;
    }
}
