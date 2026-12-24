#include "urdf2robot.h"

void FD(
    const Robot &robot,
    const Eigen::Matrix<double, 6, 1> &tau0,
    const Eigen::VectorXd &taum,
    const Eigen::Matrix<double, 6, 1> &wF0,
    const std::vector<Eigen::Matrix<double, 6, 1>> &wFm,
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
    Eigen::Matrix<double, 6, 1> &u0dot,
    Eigen::VectorXd &umdot)

//  This function solves the forward dynamics (FD) problem (it obtains the acceleration from  forces).
//
//  [u0dot,umdot] = FD(tau0,taum,wF0,wFm,t0,tm,P0,pm,I0,Im,Bij,Bi0,u0,um,robot)
//
//  :parameters:
//    * tau0 -- Base-link forces [n,f]. The torque n is projected in the body-fixed CCS, while the force f is projected in the inertial CCS -- [6x1].
//    * taum -- Joint forces/torques -- as a [n_qx1] matrix.
//    * wF0 -- Wrench acting on the base-link center-of-mass [n,f], projected in the inertial CCS -- as a [6x1] matrix.
//    * wFm -- Wrench acting on the links center-of-mass  [n,f], projected in the inertial CCS -- as a [6xn] matrix.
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
//    * robot -- Robot model (see :doc:`/Tutorial_Robot`).
//
//  :return:
//    * u0dot -- Base-link accelerations [\omegadot,rddot].
//               The angular acceleration is projected in a body-fixed CCS, while the linear acceleration is projected in the inertial CCS -- [6x1].
//    * umdot -- Manipulator joint accelerations -- [n_qx1].
//

{
    int n = robot.n_links_joints;

    int n_q = robot.num_active_q;

    Eigen::Matrix<double, 6, 1> t0dot = Eigen::Matrix<double, 6, 1>::Zero();

    std::vector<Eigen::Matrix<double, 6, 1>> tLdot = std::vector<Eigen::Matrix<double, 6, 1>>(n, Eigen::Matrix<double, 6, 1>::Zero());

    Accelerations(robot, t0, tL, P0, pm, Bi0, Bij, u0, um, Eigen::Matrix<double, 6, 1>::Zero(), Eigen::VectorXd::Zero(n_q), t0dot, tLdot);

    Eigen::Matrix<double, 6, 1> tau0_0ddot = Eigen::Matrix<double, 6, 1>::Zero();

    // Eigen::VectorXd taum_0ddot(n_q);
    Eigen::VectorXd taum_0ddot = Eigen::VectorXd::Zero(n_q);

    ID(robot, wF0, wFm, t0, tL, t0dot, tLdot, P0, pm, I0, Im, Bi0, Bij, tau0_0ddot, taum_0ddot);

    Eigen::Matrix<double, 6, 1> phi0 = tau0 - tau0_0ddot;

    Eigen::VectorXd phi = taum - taum_0ddot;

    std::vector<Eigen::Matrix<double, 6, 6>> M_hat = std::vector<Eigen::Matrix<double, 6, 6>>(n, Eigen::Matrix<double, 6, 6>::Zero());
    std::vector<Eigen::Matrix<double, 6, 1>> psi_hat = std::vector<Eigen::Matrix<double, 6, 1>>(n, Eigen::Matrix<double, 6, 1>::Zero());
    std::vector<Eigen::Matrix<double, 6, 1>> psi = std::vector<Eigen::Matrix<double, 6, 1>>(n, Eigen::Matrix<double, 6, 1>::Zero());

    Eigen::Matrix<double, 6, 6> M_hatii = Eigen::Matrix<double, 6, 6>::Zero();

    // backwards recursion
    // for (int i = n; i >= 0; --i)
    for (int i = n - 1; i >= 0; --i)
    {
        // initialize
        M_hat[i] = (Eigen::Matrix<double, 6, 6>() << Im[i], Eigen::Matrix<double, 3, 3>::Zero(),
                    Eigen::Matrix<double, 3, 3>::Zero(), robot.links[i].mass * Eigen::Matrix<double, 3, 3>::Identity())
                       .finished();

        // add children contributions
        std::vector<int> child;
        for (int k = 0; k < n; ++k)
        {
            if (robot.connectivity.child(k, i))
            {
                child.push_back(k);
            }
        }
        for (int k : child)
        {
            M_hatii = M_hat[k] - psi_hat[k] * psi[k].transpose();
            M_hat[i] += Bij(k, i).transpose() * M_hatii * Bij(k, i);
        }
        if (robot.joints[i].type == 0)
        {
            psi_hat[i] = Eigen::Matrix<double, 6, 1>::Zero();
            psi[i] = Eigen::Matrix<double, 6, 1>::Zero();
        }
        else
        {
            psi_hat[i] = M_hat[i] * pm.col(i);
            psi[i] = psi_hat[i] / (pm.col(i).transpose() * psi_hat[i]);
        }
    }

    Eigen::Matrix<double, 6, 6> M_hat0 =
        (Eigen::Matrix<double, 6, 6>() << I0, Eigen::Matrix<double, 3, 3>::Zero(),
         Eigen::Matrix<double, 3, 3>::Zero(), robot.base_link.mass * Eigen::Matrix<double, 3, 3>::Identity())
            .finished();

    Eigen::Matrix<double, 6, 6> M_hat0ii;

    std::vector<int> child_base;
    for (int i = 0; i < n; ++i)
    {
        if (robot.connectivity.child_base[i])
        {
            child_base.push_back(i);
        }
    }
    for (int i : child_base)
    {
        M_hat0ii = M_hat[i] - psi_hat[i] * psi[i].transpose();
        M_hat0 += Bi0[i].transpose() * M_hat0ii * Bi0[i];
    }

    Eigen::MatrixXd psi_hat0 = M_hat0 * P0;

    // eta
    std::vector<Eigen::Matrix<double, 6, 1>> eta(n);
    Eigen::VectorXd phi_hat(n);
    Eigen::VectorXd phi_tilde(n_q);

    // backwards recursion
    // for (int i = n; i >= 0; --i)
    for (int i = n - 1; i >= 0; --i)
    {
        // initialize
        eta[i] = Eigen::Matrix<double, 6, 1>::Zero();

        // add children contributions
        std::vector<int> child;
        for (int k = 0; k < n; ++k)
        {
            if (robot.connectivity.child(k, i))
            {
                child.push_back(k);
            }
        }
        for (int k : child)
        {
            eta[i] += Bij(k, i).transpose() * (psi[k] * phi_hat[k] + eta[k]);
        }

        phi_hat[i] = -pm.col(i).transpose() * eta[i];

        if (robot.joints[i].type != 0)
        {
            phi_hat[i] += phi(robot.joints[i].active_q_id);
            phi_tilde(robot.joints[i].active_q_id) = phi_hat[i] / (pm.col(i).transpose() * psi_hat[i]);
        }
    }

    // base-link
    Eigen::Matrix<double, 6, 1> eta0 = Eigen::Matrix<double, 6, 1>::Zero();

    // add children contributions
    for (int i : child_base)
    {
        eta0 += Bi0[i].transpose() * (psi[i] * phi_hat[i] + eta[i]);
    }

    Eigen::Matrix<double, 6, 1> phi_hat0;
    phi_hat0 = phi0 - P0.transpose() * eta0;

    // define phi_tilde0
    Eigen::Matrix<double, 6, 1> phi_tilde0;
    phi_tilde0 = (P0.transpose() * psi_hat0).inverse() * phi_hat0;

    // --- Base-link acceleration ---
    u0dot = phi_tilde0;

    // mu
    std::vector<Eigen::Matrix<double, 6, 1>> mu = std::vector<Eigen::Matrix<double, 6, 1>>(n, Eigen::Matrix<double, 6, 1>::Zero());

    umdot = Eigen::VectorXd::Zero(n_q);

    // forward recursion
    for (int i = 0; i < n; ++i)
    {
        if (robot.joints[i].parent_link == -1)
        {
            // first joint
            mu[i] = Bi0[i] * (P0 * u0dot);
        }
        else
        {
            // rest of the links
            if (robot.joints[robot.joints[i].parent_link].type != 0)
            {
                mu[i] = Bij(i, robot.joints[i].parent_link) *
                        (pm.col(robot.joints[robot.joints[i].parent_link].active_q_id) *
                             //  umdot(robot.joints[i - 1].active_q_id) +
                             umdot(robot.joints[robot.joints[i].parent_link].active_q_id) +
                         mu[robot.joints[robot.joints[i].parent_link].active_q_id]);
            }
            else
            {
                // mu[i] = Bij(i, robot.joints[i].parent_link) * mu[robot.joints[robot.joints[i].parent_link].active_q_id];
                // please note that when the parent joint is a fixed joint, the parent joint's active_q_id is -1, which is not a valid index
                mu[i] = Bij(i, robot.joints[i].parent_link) * mu[i - 1];
            }
        }

        // initialize
        if (robot.joints[i].type != 0)
        {
            umdot(robot.joints[i].active_q_id) = phi_tilde(robot.joints[i].active_q_id) - psi[i].transpose() * mu[i];
        }
    }
}