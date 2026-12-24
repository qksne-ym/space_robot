#include "urdf2robot.h"

void Accelerations(
    const Robot &robot,
    const Eigen::Matrix<double, 6, 1> &t0,
    const std::vector<Eigen::Matrix<double, 6, 1>> &tL,
    const Eigen::Matrix<double, 6, 6> &P0,
    const Eigen::MatrixXd &pm,
    const std::vector<Eigen::Matrix<double, 6, 6>> &Bi0,
    const Eigen::Matrix<Eigen::Matrix<double, 6, 6>, Eigen::Dynamic, Eigen::Dynamic> &Bij,
    const Eigen::Matrix<double, 6, 1> &u0,
    const Eigen::VectorXd &um,
    const Eigen::Matrix<double, 6, 1> &u0dot,
    const Eigen::VectorXd &umdot,
    Eigen::Matrix<double, 6, 1> &t0dot,
    std::vector<Eigen::Matrix<double, 6, 1>> &tLdot)
//  Computes the operational-space accelerations (twist-rate) of the multibody system.
//
//  [t0dot,tLdot]=Accelerations(t0,tL,P0,pm,Bi0,Bij,u0,um,u0dot,umdot,robot)
//
//  :parameters:
//    * t0 -- Base-link twist [\omega,rdot], projected in the inertial CCS -- as a [6x1] matrix.
//    * tL -- Manipulator twist [\omega,rdot], projected in the inertial CCS -- as a [6xn] matrix.
//    * Bij -- Twist-propagation matrix (for manipulator i>0 and j>0) -- as a [6x6xn] matrix.
//    * Bi0 -- Twist-propagation matrix (for i>0 and j=0) -- as a [6x6xn] matrix.
//    * P0 -- Base-link twist-propagation "vector" -- as a [6x6] matrix.
//    * pm -- Manipulator twist-propagation "vector" -- as a [6xn] matrix.
//    * u0 -- Base-link velocities [\omega,rdot]. 
//            The angular velocity is projected in the body-fixed CCS, while the linear velocity is projected in the inertial CCS -- [6x1].
//    * um -- Joint velocities -- [n_qx1].
//    * u0dot -- Base-link accelerations [\omegadot,rddot]. The angular acceleration is projected in a body-fixed CCS, while the linear acceleration is projected in the inertial CCS -- [6x1].
//    * umdot -- Manipulator joint accelerations -- [n_qx1].
//    * robot -- Robot model (see :doc:`/Tutorial_Robot`).
//
//  :return:
//    * t0dot -- Base-link twist-rate vector \omegadot,rddot], projected in inertial frame -- as a [6x1] matrix.
//    * tLdot -- Manipulator twist-rate vector \omegadot,rddot], projected in inertial frame -- as a [6xn] matrix.
//
{
    int n = robot.n_links_joints;

    Eigen::Matrix<double, 6, 6> Omega0 = Eigen::Matrix<double, 6, 6>::Zero();
    Omega0 << SkewSym(t0.head(3)), Eigen::Matrix<double, 3, 3>::Zero(),
        Eigen::Matrix<double, 3, 3>::Zero(), Eigen::Matrix<double, 3, 3>::Zero();

    // initialize Omegam as a zero matrix
    std::vector<Eigen::Matrix<double, 6, 6>> Omegam = std::vector<Eigen::Matrix<double, 6, 6>>(n, Eigen::Matrix<double, 6, 6>::Zero());
    for (int i = 0; i < n; i++)
    {
        Omegam[i] << SkewSym(tL[i].head(3)), Eigen::Matrix<double, 3, 3>::Zero(),
            Eigen::Matrix<double, 3, 3>::Zero(), SkewSym(tL[i].head(3));
    }

    // t0dot = dot(P0 * u0) = dot(P0) * u0 + P0 * u0dot.
    // P0 = [R0, 0; 0, I3], dot(P0) = [dot(R0), 0; 0, 0]
    t0dot = Omega0 * P0 * u0 + P0 * u0dot;

    // resize and initialize tLdot as a vector of size n with each element as a zero matrix
    tLdot = std::vector<Eigen::Matrix<double, 6, 1>>(n, Eigen::Matrix<double, 6, 1>::Zero());

    // Forward recursion
    for (int i = 0; i < n; i++)
    {
        if (robot.joints[i].parent_link == -1)
        {
            // First Link
            tLdot[i] = Bi0[i] * t0dot +
                       (Eigen::Matrix<double, 6, 6>() << Eigen::Matrix<double, 3, 3>::Zero(), Eigen::Matrix<double, 3, 3>::Zero(),
                        SkewSym(t0.tail(3) - tL[i].tail(3)), Eigen::Matrix<double, 3, 3>::Zero())
                               .finished() *
                           t0;
        }
        else
        {
            // Rest of the links
            // note that: ti = Bij * tj + pi * qi_dot
            tLdot[i] = Bij(i, robot.joints[i].parent_link) * tLdot[robot.joints[i].parent_link] +
                       (Eigen::Matrix<double, 6, 6>() << Eigen::Matrix<double, 3, 3>::Zero(), Eigen::Matrix<double, 3, 3>::Zero(),
                        SkewSym(tL[robot.joints[i].parent_link].tail(3) - tL[i].tail(3)), Eigen::Matrix<double, 3, 3>::Zero())
                               .finished() *
                           tL[robot.joints[i].parent_link];
        }

        // Add joint contribution
        if (robot.joints[i].type != 0)
        {
            tLdot[i] += Omegam[i] * pm.col(i) * um(robot.joints[i].active_q_id) + pm.col(i) * umdot(robot.joints[i].active_q_id);
        }
        else
        {
        }
    }
}