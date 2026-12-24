#include "urdf2robot.h"

void NOCdot(
    const Robot &robot,
    const Eigen::Matrix<double, 3, 1> &r0,
    const Eigen::Matrix<double, 6, 1> &t0,
    const std::vector<Eigen::Matrix<double, 3, 1>> &rL,
    const std::vector<Eigen::Matrix<double, 6, 1>> &tL,
    const Eigen::Matrix<double, 6, 6> &P0,
    const Eigen::MatrixXd &pm,
    Eigen::MatrixXd &NOCdot_matrix)

// Computes the Natural Orthogonal Complement (NOC) matrix time-derivative.
// :parameters:
//   * r0 -- Position of the base-link, projected in the inertial CCS -- [3x1].
//   * t0 -- Base-link twist [\omega,rdot], projected in the inertial CCS -- as a [6x1] matrix.
//   * rL -- Positions of the links, projected in the inertial CCS -- as a vector of [3x1] matrices.
//   * tL -- Manipulator twist [\omega,rdot], projected in the inertial CCS -- as a [6xn] matrix.
//   * P0 -- Base-link twist-propagation "vector" -- as a [6x6] matrix.
//   * pm -- Manipulator twist-propagation "vector" -- as a [6xn] matrix.
//   * robot -- Robot model.
//
// :return:
//   * NOCdot -- Natural Orthogonal Complement (NOC) matrix time-derivative -- a [(6 + 6 * n) x (6 + num_active_q)] matrix.
//

{
    // Number of links and joints
    int n = robot.n_links_joints;

    // Pre-allocate NOCdot
    NOCdot_matrix = Eigen::MatrixXd::Zero(6 + 6 * n, 6 + robot.num_active_q);

    // Base-link contribution
    Eigen::Matrix<double, 6, 6> Omega0 = (Eigen::Matrix<double, 6, 6>() << SkewSym(t0.head(3)), Eigen::Matrix<double, 3, 3>::Zero(),
                                          Eigen::Matrix<double, 3, 3>::Zero(), Eigen::Matrix<double, 3, 3>::Zero())
                                             .finished();

    NOCdot_matrix.block(0, 0, 6, 6 + robot.num_active_q) << Omega0 * P0, Eigen::MatrixXd::Zero(6, robot.num_active_q);

    // Manipulator contribution
    Eigen::Matrix<double, 6, 6> J0doti;
    // initialize J0doti
    J0doti.setZero();

    Eigen::MatrixXd Jmdoti;
    // resize Jmdoti
    Jmdoti.resize(6, robot.num_active_q);
    // initialize Jmdoti
    Jmdoti.setZero();

    for (int i = 0; i < n; ++i)
    {
        // Call Jacob to compute Jacobian
        Jacobdot(robot, rL[i], tL[i], r0, t0, rL, tL, P0, pm, i, J0doti, Jmdoti);

        // Append Jacobian to the NOC
        NOCdot_matrix.block(6 + 6 * i, 0, 6, 6 + robot.num_active_q) << J0doti, Jmdoti;

        // // print out NOCdot_matrix
        // std::cout << "NOCdot_matrix = " << std::endl;
        // std::cout << NOCdot_matrix << std::endl;
    }
}
