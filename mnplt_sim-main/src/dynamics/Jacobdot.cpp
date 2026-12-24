#include "urdf2robot.h"

void Jacobdot(
    const Robot &robot,
    const Eigen::Matrix<double, 3, 1> &rp,
    const Eigen::Matrix<double, 6, 1> &tp,
    const Eigen::Matrix<double, 3, 1> &r0,
    const Eigen::Matrix<double, 6, 1> &t0,
    const std::vector<Eigen::Matrix<double, 3, 1>> &rL,
    const std::vector<Eigen::Matrix<double, 6, 1>> &tL,
    const Eigen::Matrix<double, 6, 6> &P0,
    const Eigen::MatrixXd &pm,
    const int rp_link_index,
    Eigen::Matrix<double, 6, 6> &J0dot,
    Eigen::MatrixXd &Jmdot)

// Computes the geometric Jacobian time-derivative of a point `p` on link `i`.
// [J0dot, Jmdot]=Jacobdot(rp,tp,r0,t0,rL,tL,P0,pm,i,robot)
// :parameters:
//   * rp -- Position of the point of interest, projected in the inertial CCS -- [3x1].
//   * tp -- Twist of the point of interest [\omega,rdot], projected in the intertial CCS -- [6x1].
//   * r0 -- Position of the base-link center-of-mass with respect to the origin of the inertial frame, projected in the inertial CCS -- [3x1].
//   * t0 -- Base-link twist [\omega,rdot], projected in the inertial CCS -- as a [6x1] matrix.
//   * rL -- Positions of the links, projected in the inertial CCS -- as a vector of [3x1] matrices.
//   * tL -- Manipulator twist [\omega,rdot], projected in the inertial CCS -- as a [6xn] matrix.
//   * P0 -- Base-link twist-propagation "vector" -- as a [6x6] matrix.
//   * pm -- Manipulator twist-propagation "vector" -- as a [6xn] matrix.
//   * i -- Link id where the point `p` is located -- int 0 to n.
//   * robot -- Robot model (see :doc:`/Tutorial_Robot`).
//
// :return:
//   * J0dot -- Base-link Jacobian time-derivative -- as a [6x6] matrix.
//   * Jmdot -- Manipulator Jacobian time-derivative -- as a [6 x num_active_q] matrix.
//
// Examples:
//
//   To compute the acceleration of a point ``p`` on the ith link:
//
//   %Compute Jacobians
//   [J0, Jm]=Jacob(rp,r0,rL,P0,pm,i,robot);
//   Compute Jacobians time-derivatives
//   [J0dot, Jmdot]=Jacobdot(rp,tp,r0,t0,rL,tL,P0,pm,i,robot)
//   %Twist-rate of that point
//   tpdot=J0*u0dot+J0dot*u0+Jm*umdot+Jmdot*um;
//
{
    // Compute Omega0 and Omegam
    Eigen::Matrix<double, 6, 6> Omega0;

    Omega0 << SkewSym(t0.head(3)), Eigen::Matrix<double, 3, 3>::Zero(),
        Eigen::Matrix<double, 3, 3>::Zero(), Eigen::Matrix<double, 3, 3>::Zero();

    std::vector<Eigen::Matrix<double, 6, 6>> Omegam(robot.n_links_joints);

    for (int j = 0; j <= rp_link_index; ++j)
    {
        Omegam[j] << SkewSym(tL[j].head(3)), Eigen::Matrix<double, 3, 3>::Zero(),
            Eigen::Matrix<double, 3, 3>::Zero(), SkewSym(tL[j].head(3));
    }

    // Compute Jacobian time-derivative
    // base link Jacobian time-derivative

    J0dot = (Eigen::Matrix<double, 6, 6>() << Eigen::Matrix<double, 3, 3>::Identity(), Eigen::Matrix<double, 3, 3>::Zero(),
             SkewSym(r0 - rp), Eigen::Matrix<double, 3, 3>::Identity())
                    .finished() *
                Omega0 * P0 +
            (Eigen::Matrix<double, 6, 6>() << Eigen::Matrix<double, 3, 3>::Zero(), Eigen::Matrix<double, 3, 3>::Zero(),
             SkewSym(t0.tail(3) - tp.tail(3)), Eigen::Matrix<double, 3, 3>::Zero())
                    .finished() *
                P0;

    // Jmdot(6, robot.num_active_q);

    Jmdot = Eigen::MatrixXd::Zero(6, robot.num_active_q);

    int joints_num = 0;

    for (int j = 0; j <= rp_link_index; ++j)
    {
        // If joint is not fixed
        if (robot.joints[j].type != 0)
        {
            if (robot.connectivity.branch(rp_link_index, j) == 1)
            {
                Jmdot.block<6, 1>(0, robot.joints[j].active_q_id) =
                    ((Eigen::Matrix<double, 6, 6>() << Eigen::Matrix<double, 3, 3>::Identity(), Eigen::Matrix<double, 3, 3>::Zero(),
                      SkewSym(rL[j] - rp), Eigen::Matrix<double, 3, 3>::Identity())
                         .finished() *
                     Omegam[j] * pm.block<6, 1>(0, j)) +
                    ((Eigen::Matrix<double, 6, 6>() << Eigen::Matrix<double, 3, 3>::Zero(), Eigen::Matrix<double, 3, 3>::Zero(),
                      SkewSym(tL[j].tail(3) - tp.tail(3)), Eigen::Matrix<double, 3, 3>::Zero())
                         .finished() *
                     pm.block<6, 1>(0, j));
            }
            else
            {
                // zero
                Jmdot.block<6, 1>(0, robot.joints[j].active_q_id) = Eigen::MatrixXd::Zero(6, 1);
            }
            joints_num++;
        }
    }

    // // print J0dot
    // std::cout << "J0dot: " << std::endl;
    // std::cout << J0dot << std::endl;

    // // print Jmdot
    // std::cout << "Jmdot: " << std::endl;
    // std::cout << Jmdot << std::endl;
}