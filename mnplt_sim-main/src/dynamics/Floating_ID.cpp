#include "urdf2robot.h"

void Floating_ID(
    const Robot &robot,
    const Eigen::Matrix<double, 6, 1> &wF0,
    const std::vector<Eigen::Matrix<double, 6, 1>> &wFm,
    const std::vector<Eigen::Matrix<double, 6, 6>> &Mm_tilde,
    const Eigen::Matrix<double, 6, 6> &H0,
    const Eigen::Matrix<double, 6, 1> &t0,
    const std::vector<Eigen::Matrix<double, 6, 1>> &tL,
    const Eigen::Matrix<double, 6, 6> &P0,
    const Eigen::MatrixXd &pm,
    const Eigen::Matrix<double, 3, 3> &I0,
    const std::vector<Eigen::Matrix<double, 3, 3>> &Im,
    const std::vector<Eigen::Matrix<double, 6, 6>> &Bi0,
    const Eigen::Matrix<Eigen::Matrix<double, 6, 6>, Eigen::Dynamic, Eigen::Dynamic> &Bij,
    const Eigen::Matrix<double, 6, 1> &u0,
    const Eigen::VectorXd &um,
    const Eigen::VectorXd &umdot,
    Eigen::Matrix<double, 6, 1> &u0dot,
    Eigen::VectorXd &taum)

//  This function solves the inverse dynamics problem (it obtains the generalized forces from the accelerations) for a manipulator with a floating base.
//
//  [taum,u0dot] = Floating_ID(wF0,wFm,Mm_tilde,H0,t0,tm,P0,pm,I0,Im,Bij,Bi0,u0,um,umdot,robot)
//
//  :parameters:
//    * wF0 -- Wrench acting on the base-link center-of-mass [n,f], projected in the inertial CCS -- as a [6x1] matrix.
//    * wFm -- Wrench acting on the links center-of-mass  [n,f], projected in the inertial CCS -- as a [6xn] matrix.
//    * Mm_tilde -- Manipulator mass composite body matrix -- as a [6x6xn] matrix.
//    * H0 -- Base-link inertia matrix -- as a [6x6] matrix.
//    * t0 -- Base-link twist [\omega,rdot], projected in the inertial CCS -- as a [6x1] matrix.
//    * tL -- Manipulator twist [\omega,rdot], projected in the inertial CCS -- as a [6xn] matrix.
//    * P0 -- Base-link twist-propagation "vector" -- as a [6x6] matrix.
//    * pm -- Manipulator twist-propagation "vector" -- as a [6xn] matrix.
//    * I0 -- Base-link inertia matrix, projected in the inertial CCS -- as a [3x3] matrix.
//    * Im -- Links inertia matrices, projected in the inertial CCS -- as a [3x3xn] matrix.
//    * Bij -- Twist-propagation matrix (for manipulator i>0 and j>0) -- as a [6x6xn] matrix.
//    * Bi0 -- Twist-propagation matrix (for i>0 and j=0) -- as a [6x6xn] matrix.
//    * u0 -- Base-link velocities [\omega,rdot]. The angular velocity is projected in the body-fixed CCS, while the linear velocity is projected in the inertial CCS -- [6x1].
//    * um -- Joint velocities -- [n_qx1].
//    * umdot -- Manipulator joint accelerations -- [n_qx1].
//    * robot -- Robot model (see :doc:`/Tutorial_Robot`).
//
//  :return:
//    * u0dot -- Base-link accelerations [\omegadot,rddot], projected in the inertial CCS -- [6x1].
//    * taum -- Joint forces/torques -- as a [n_qx1] matrix.
//

{
    int n = robot.n_links_joints;

    int n_q = robot.num_active_q;

    Eigen::Matrix<double, 6, 1> t0dot;

    std::vector<Eigen::Matrix<double, 6, 1>> tLdot(n);

    // define and initialize u0dot_temp
    Eigen::Matrix<double, 6, 1> u0dot_temp = Eigen::Matrix<double, 6, 1>::Zero();

    Accelerations(robot, t0, tL, P0, pm, Bi0, Bij, u0, um, u0dot_temp, umdot, t0dot, tLdot);

    Eigen::Matrix<double, 6, 1> tau0_0ddot = Eigen::Matrix<double, 6, 1>::Zero();

    Eigen::VectorXd taum_temp = Eigen::VectorXd::Zero(n_q);

    ID(robot, wF0, wFm, t0, tL, t0dot, tLdot, P0, pm, I0, Im, Bi0, Bij, tau0_0ddot, taum_temp);

    // pre-allocate kappa
    std::vector<Eigen::Matrix<double, 6, 1>> kappa = std::vector<Eigen::Matrix<double, 6, 1>>(n, Eigen::Matrix<double, 6, 1>::Zero());

    // compute kappa
    for (int i = 0; i < n; i++)
    {
        kappa[i] = pm.col(i).transpose() * Mm_tilde[i] * Bi0[i];
    }
    // compute base-link acceleration
    u0dot = -H0.inverse() * tau0_0ddot;
    // update joint forces
    for (int i = 0; i < n; i++)
    {
        if (robot.joints[i].type != 0)
        {
            taum(robot.joints[i].active_q_id) = kappa[i].transpose() * P0 * u0dot + taum_temp(robot.joints[i].active_q_id);
        }
    }
}