#include "urdf2robot.h"

void ID(
    const Robot &robot,
    const Eigen::Matrix<double, 6, 1> &wF0,
    const std::vector<Eigen::Matrix<double, 6, 1>> &wFm,
    const Eigen::Matrix<double, 6, 1> &t0,
    const std::vector<Eigen::Matrix<double, 6, 1>> &tL,
    const Eigen::Matrix<double, 6, 1> &t0dot,
    const std::vector<Eigen::Matrix<double, 6, 1>> &tLdot,
    const Eigen::Matrix<double, 6, 6> &P0,
    const Eigen::MatrixXd &pm,
    const Eigen::Matrix<double, 3, 3> &I0,
    const std::vector<Eigen::Matrix<double, 3, 3>> &Im,
    const std::vector<Eigen::Matrix<double, 6, 6>> &Bi0,
    const Eigen::Matrix<Eigen::Matrix<double, 6, 6>, Eigen::Dynamic, Eigen::Dynamic> &Bij,
    Eigen::Matrix<double, 6, 1> &tau0,
    Eigen::VectorXd &taum)

//  This function solves the inverse dynamics (ID) problem (it obtains the forces from the acceleration).
//
//  [tau0,taum] = ID(wF0,wFm,t0,tm,t0dot,tm_dot,P0,pm,I0,Im,Bij,Bi0,robot)
//
//  :parameters:
//    * wF0 -- Wrench acting on the base-link center-of-mass [n,f], projected in the inertial CCS -- as a Eigen::Matrix<double, 6, 1>.
//    * wFm -- Wrench acting on the links center-of-mass  [n,f], projected in the inertial CCS -- as a vector of Eigen::Matrix<double, 6, 1>.
//    * t0 -- Base-link twist [\omega,rdot], projected in the inertial CCS -- as a Eigen::Matrix<double, 6, 1>.
//    * tL -- Manipulator twist [\omega,rdot], projected in the inertial CCS -- as a vector of Eigen::Matrix<double, 6, 1>.
//    * t0dot -- Base-link twist-rate [\omegadot,rddot], projected in the inertial frame -- as a Eigen::Matrix<double, 6, 1>.
//    * tLdot -- Manipulator twist-rate [\omegadot,rddot], projected in the inertial frame -- as a vector of Eigen::Matrix<double, 6, 1>.
//    * P0 -- Base-link twist-propagation "vector" -- as a [6x6] matrix.
//    * pm -- Manipulator twist-propagation "vector" -- as a dynamic matrix.
//    * I0 -- Base-link inertia matrix, projected in the inertial CCS -- as a [3x3] matrix.
//    * Im -- Links inertia matrices, projected in the inertial CCS -- as a vector of [3x3] matrices.
//    * Bi0 -- Twist-propagation matrix (for i>0 and j=0) -- as a vector of [6x6] matrices.
//    * Bij -- Twist-propagation matrix (for manipulator i>0 and j>0) -- as a dynamic matrix of [6x6] matrices.
//    * robot -- Robot model (see :doc:`/Tutorial_Robot`).
//
//  :return:
//    * tau0 -- Base-link forces [n,f].
//              The torque n is projected in the body-fixed CCS, while the force f is projected in the inertial CCS -- [6x1].
//    * taum -- Joint forces/torques -- as a [n_qx1] matrix.

{
    int n = robot.n_links_joints;

    Eigen::Matrix<double, 6, 6> Mdot0;

    Mdot0 << SkewSym(t0.head(3)) * I0, Eigen::Matrix<double, 3, 3>::Zero(),
        Eigen::Matrix<double, 3, 3>::Zero(), Eigen::Matrix<double, 3, 3>::Zero();

    // define and initialize Mdot
    std::vector<Eigen::Matrix<double, 6, 6>> Mdot(n, Eigen::Matrix<double, 6, 6>::Zero());

    for (int i = 0; i < n; i++)
    {
        Mdot[i] << SkewSym(tL[i].head(3)) * Im[i], Eigen::Matrix<double, 3, 3>::Zero(),
            Eigen::Matrix<double, 3, 3>::Zero(), Eigen::Matrix<double, 3, 3>::Zero();
    }
    // wq0 denotes the internal wrench from other links acting on the base link
    Eigen::Matrix<double, 6, 1> wq0 =
        (Eigen::Matrix<double, 6, 6>() << I0, Eigen::Matrix<double, 3, 3>::Zero(),
         Eigen::Matrix<double, 3, 3>::Zero(), robot.base_link.mass * Eigen::Matrix<double, 3, 3>::Identity())
                .finished() *
            t0dot +
        Mdot0 * t0 - wF0;

    std::vector<Eigen::Matrix<double, 6, 1>> wq = std::vector<Eigen::Matrix<double, 6, 1>>(n, Eigen::Matrix<double, 6, 1>::Zero());
    // wq denotes the internal wrench from other links acting on the manipulator links
    for (int i = 0; i < n; i++)
    {
        wq[i] = (Eigen::Matrix<double, 6, 6>() << Im[i], Eigen::Matrix<double, 3, 3>::Zero(),
                 Eigen::Matrix<double, 3, 3>::Zero(), robot.links[i].mass * Eigen::Matrix<double, 3, 3>::Identity())
                        .finished() *
                    tLdot[i] +
                Mdot[i] * tL[i] - wFm[i];
    }

    std::vector<Eigen::Matrix<double, 6, 1>> wq_tilde = std::vector<Eigen::Matrix<double, 6, 1>>(n, Eigen::Matrix<double, 6, 1>::Zero());

    for (int i = n - 1; i >= 0; --i)
    {
        // initialize wq_tilde
        wq_tilde[i] = wq[i];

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
            wq_tilde[i] += Bij(k, i).transpose() * wq_tilde[k];
        }
    }

    Eigen::Matrix<double, 6, 1> wq_tilde0 = wq0;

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
        wq_tilde0 += Bi0[i].transpose() * wq_tilde[i];
    }

    tau0 = P0.transpose() * wq_tilde0; // transform the forces from the inertial CCS to the body-fixed CCS

    taum.resize(robot.num_active_q);

    taum.setZero();

    for (int i = 0; i < n; ++i)
    {
        if (robot.joints[i].type != 0)
        {
            taum(robot.joints[i].active_q_id) = pm.col(i).transpose() * wq_tilde[i];
        }
    }
}