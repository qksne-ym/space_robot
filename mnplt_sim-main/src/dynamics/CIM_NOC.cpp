#include "urdf2robot.h"

void CIM_NOC(
    const Robot &robot,
    const Eigen::MatrixXd &NOC_matrix,
    const Eigen::MatrixXd &NOCdot_matrix,
    const Eigen::Matrix<double, 6, 1> &t0,
    const std::vector<Eigen::Matrix<double, 6, 1>> &tL,
    const Eigen::Matrix<double, 3, 3> &I0,
    const std::vector<Eigen::Matrix<double, 3, 3>> &Im,
    Eigen::MatrixXd &C)

//  Computes the generalized Convective Inertia Matrix C of the multibody system.
//
//  This function is LESS EFFICENT that the `CIM` function, as it doesn't use the recursive algorithms.
//
//  [C]=CIM_NOC(N,Ndot,t0,tL,I0,Im,robot)
//
//  :parameters:
//    * N -- Natural Orthogonal Complement (NOC) matrix -- a [(6+6*n)x(6+n_q)] matrix.
//    * Ndot -- Natural Orthogonal Complement (NOC) matrix time-derivative -- as a [(6+6*n)x(6+n_q)] matrix.
//    * t0 -- Base-link twist [\omega,rdot], projected in the inertial CCS -- as a [6x1] matrix.
//    * tL -- Manipulator twist [\omega,rdot], projected in the inertial CCS -- as a [6xn] matrix.
//    * I0 -- Base-link inertia matrix, projected in the inertial CCS -- as a [3x3] matrix.
//    * Im -- Links inertia matrices, projected in the inertial CCS -- as a [3x3xn] matrix.
//    * robot -- Robot model (see :doc:`/Tutorial_Robot`).
//
//  :return:
//    C -> Generalized Convective Inertia Matrix -- as a [(6+n_q)x(6+n_q)] matrix.
//

{
    int n = robot.n_links_joints;

    // Generalized mass matrix
    Eigen::MatrixXd M(6 + 6 * n, 6 + 6 * n);

    // initialize M as a zero matrix
    M.setZero();

    // Base-link contribution
    M.block(0, 0, 6, 6) << I0, Eigen::Matrix<double, 3, 3>::Zero(3, 3),
        Eigen::Matrix<double, 3, 3>::Zero(3, 3), robot.base_link.mass * Eigen::Matrix<double, 3, 3>::Identity();

    // Manipulator contribution
    for (int i = 0; i < n; ++i)
    {
        M.block(6 + 6 * i, 6 + 6 * i, 6, 6) << Im[i], Eigen::Matrix<double, 3, 3>::Zero(3, 3),
            Eigen::Matrix<double, 3, 3>::Zero(3, 3), robot.links[i].mass * Eigen::Matrix<double, 3, 3>::Identity();
    }

    // Omega0
    Eigen::Matrix<double, 6, 6> Omega0 = Eigen::Matrix<double, 6, 6>::Zero();
    Omega0 << SkewSym(t0.head(3)), Eigen::Matrix<double, 3, 3>::Zero(3, 3),
        Eigen::Matrix<double, 3, 3>::Zero(3, 3), SkewSym(t0.head(3));

    // Initialize Omegam as a vector of Eigen::Matrix<double, 6, 6>
    std::vector<Eigen::Matrix<double, 6, 6>> Omegam = std::vector<Eigen::Matrix<double, 6, 6>>(n, Eigen::Matrix<double, 6, 6>::Zero());

    for (int j = 0; j < n; ++j)
    {
        Omegam[j] << SkewSym(tL[j].head(3)), Eigen::Matrix<double, 3, 3>::Zero(3, 3),
            Eigen::Matrix<double, 3, 3>::Zero(3, 3), SkewSym(tL[j].head(3));
    }

    // Mdot
    Eigen::MatrixXd Mdot(6 + 6 * n, 6 + 6 * n);
    // initialize Mdot as a zero matrix
    Mdot.setZero();

    Mdot.block(0, 0, 6, 6) << Omega0.block(0, 0, 3, 3) * I0, Eigen::Matrix<double, 3, 3>::Zero(3, 3),
        Eigen::Matrix<double, 3, 3>::Zero(3, 3), Eigen::Matrix<double, 3, 3>::Zero(3, 3);

    for (int i = 0; i < n; ++i)
    {
        Mdot.block(6 + 6 * i, 6 + 6 * i, 6, 6) << Omegam[i].block(0, 0, 3, 3) * Im[i], Eigen::Matrix<double, 3, 3>::Zero(3, 3),
            Eigen::Matrix<double, 3, 3>::Zero(3, 3), Eigen::Matrix<double, 3, 3>::Zero(3, 3);
    }

    // Convective Inertia Matrix
    C = NOC_matrix.transpose() * (M * NOCdot_matrix + Mdot * NOC_matrix);
}
