#include "urdf2robot.h"

void CIM(
    const Robot &robot,
    const Eigen::Matrix<double, 6, 1> &t0,
    const std::vector<Eigen::Matrix<double, 6, 1>> &tL,
    const Eigen::Matrix<double, 3, 3> &I0,
    const std::vector<Eigen::Matrix<double, 3, 3>> &Im,
    const Eigen::Matrix<double, 6, 6> &M0_tilde,
    const std::vector<Eigen::Matrix<double, 6, 6>> &Mm_tilde,
    const Eigen::Matrix<Eigen::Matrix<double, 6, 6>, Eigen::Dynamic, Eigen::Dynamic> &Bij,
    const std::vector<Eigen::Matrix<double, 6, 6>> &Bi0,
    const Eigen::Matrix<double, 6, 6> &P0,
    const Eigen::MatrixXd &pm,
    Eigen::Matrix<double, 6, 6> &C0,
    Eigen::MatrixXd &C0m,
    Eigen::MatrixXd &Cm0,
    Eigen::MatrixXd &Cm)

//  Computes the Generalized Convective Inertia Matrix C of the multibody system.
//
// This function refers to formulas 25, 26, 27, and 28 in the paper of
// "Dynamics of Serial Multibody Systems Using the Decoupled Natural Orthogonal Complement Matrices"
//
//  :parameters:
//    * t0 -- Base-link twist [\omega,rdot], projected in the inertial CCS -- as a Eigen::Matrix<double, 6, 1>.
//    * tL -- Manipulator twist [\omega,rdot], projected in the inertial CCS -- as a vector of [6x1] matrices.
//    * I0 -- Base-link inertia matrix, projected in the inertial CCS -- as a [3x3] matrix.
//    * Im -- Links inertia matrices, projected in the inertial CCS -- as a vector of [3x3] matrices.
//    * M0_tilde -- Base-link mass composite body matrix -- as a [6x6] matrix .
//    * Mm_tilde -- Manipulator mass composite body matrix -- as a vector of [6x6] matrices.
//    * Bij -- Twist-propagation matrix (for manipulator i>0 and j>0) -- as a dynamic matrix of [6x6] matrices.
//    * Bi0 -- Twist-propagation matrix (for i>0 and j=0) -- as a vector of [6x6] matrices.
//    * P0 -- Base-link twist-propagation "vector" -- as a [6x6] matrix.
//    * pm -- Manipulator twist-propagation "vector" -- as a [6xn] matrix.
//    * robot -- Robot model (see :doc:`/Tutorial_Robot`).
//
//  :return:
//    * C0 -> Base-link convective inertia matrix -- as a [6x6] matrix.
//    * C0m -> Base-link - manipulator coupling convective inertia matrix -- as a [6xn_q] matrix.
//    * Cm0 -> Manipulator - base-link coupling convective inertia matrix -- as a [n_qx6] matrix.
//    * Cm -> Manipulator convective inertia matrix -- as a [n_qxn_q] matrix.
//

{
    int n = robot.n_links_joints;

    int n_q = robot.num_active_q;

    // ------ Omega ------
    // Base-link
    Eigen::Matrix<double, 6, 6> Omega0 =
        (Eigen::Matrix<double, 6, 6>() << SkewSym(t0.head(3)), Eigen::Matrix<double, 3, 3>::Zero(),
         Eigen::Matrix<double, 3, 3>::Zero(), Eigen::Matrix<double, 3, 3>::Zero())
            .finished();

    // Manipulators
    std::vector<Eigen::Matrix<double, 6, 6>> Omegam = std::vector<Eigen::Matrix<double, 6, 6>>(n, Eigen::Matrix<double, 6, 6>::Zero());

    for (int i = 0; i < n; ++i)
    {
        Omegam[i] = (Eigen::Matrix<double, 6, 6>() << SkewSym(tL[i].head(3)), Eigen::Matrix<double, 3, 3>::Zero(),
                     Eigen::Matrix<double, 3, 3>::Zero(), SkewSym(tL[i].head(3)))
                        .finished();
    }

    // ------ Mdot ------
    // Base-link
    Eigen::Matrix<double, 6, 6> Mdot0 =
        (Eigen::Matrix<double, 6, 6>() << Omega0.block<3, 3>(0, 0) * I0, Eigen::Matrix<double, 3, 3>::Zero(),
         Eigen::Matrix<double, 3, 3>::Zero(), Eigen::Matrix<double, 3, 3>::Zero())
            .finished();

    // Manipulators
    std::vector<Eigen::Matrix<double, 6, 6>> Mdotm = std::vector<Eigen::Matrix<double, 6, 6>>(n, Eigen::Matrix<double, 6, 6>::Zero());

    for (int i = 0; i < n; ++i)
    {

        Mdotm[i] = (Eigen::Matrix<double, 6, 6>() << Omegam[i].block<3, 3>(0, 0) * Im[i], Eigen::Matrix<double, 3, 3>::Zero(),
                    Eigen::Matrix<double, 3, 3>::Zero(), Eigen::Matrix<double, 3, 3>::Zero())
                       .finished();
    }

    // ------ Mdotm tilde ------
    std::vector<Eigen::Matrix<double, 6, 6>> Mdot_tilde = std::vector<Eigen::Matrix<double, 6, 6>>(n, Eigen::Matrix<double, 6, 6>::Zero());

    // from equation (28)
    for (int i = n - 1; i >= 0; --i)
    {
        // Initialize
        Mdot_tilde[i] = Mdotm[i];

        // Add children contributions
        std::vector<int> child;

        for (int j = 0; j < n; ++j)
        {
            if (robot.connectivity.child(j, i))
            {
                child.push_back(j);
            }
        }

        for (int j : child)
        {
            Mdot_tilde[i] += Mdot_tilde[j];
        }
    }

    // base link
    Eigen::Matrix<double, 6, 6> Mdot0_tilde = Mdot0;

    std::vector<int> child_base;

    for (int j = 0; j < n; ++j)
    {
        if (robot.connectivity.child_base(j))
        {
            child_base.push_back(j);
        }
    }

    for (int j : child_base)
    {
        Mdot0_tilde += Mdot_tilde[j];
    }

    // ------ Bdot ------
    // Pre-allocate Bdotij
    Eigen::Matrix<Eigen::Matrix<double, 6, 6>, Eigen::Dynamic, Eigen::Dynamic> Bdotij(n, n);

    // compute Bdotij
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            if (robot.connectivity.branch(i, j) == 1)
            {
                // Links are in the same branch
                Bdotij(i, j) =
                    (Eigen::Matrix<double, 6, 6>() << Eigen::Matrix<double, 3, 3>::Zero(), Eigen::Matrix<double, 3, 3>::Zero(),
                     SkewSym(tL[j].tail(3) - tL[i].tail(3)), Eigen::Matrix<double, 3, 3>::Zero())
                        .finished();
            }
            else
            {
                // Links are not in the same branch
                Bdotij(i, j) = Eigen::Matrix<double, 6, 6>::Zero();
            }
        }
    }

    // ------ Hij tilde ------
    // refers to equation (28)
    Eigen::Matrix<Eigen::Matrix<double, 6, 6>, Eigen::Dynamic, Eigen::Dynamic> Hij_tilde(n, n);

    for (int i = n - 1; i >= 0; --i)
    {
        for (int j = n - 1; j >= 0; --j)
        {
            Hij_tilde(i, j) = Mm_tilde[i] * Bdotij(i, j);

            // Add children contributions
            std::vector<int> child;
            // find children
            for (int k = 0; k < n; ++k)
            {
                if (robot.connectivity.child(k, i))
                {
                    child.push_back(k);
                }
            }

            for (auto k : child)
            {
                Hij_tilde(i, j) += Bij(k, i).transpose() * Hij_tilde(k, i);
            }
        }
    }

    // Hi0_tilde
    std::vector<Eigen::Matrix<double, 6, 6>> Hi0_tilde(n);

    for (int i = n - 1; i >= 0; --i)
    {
        Eigen::Matrix<double, 6, 6> Bdot =
            (Eigen::Matrix<double, 6, 6>() << Eigen::Matrix<double, 3, 3>::Zero(), Eigen::Matrix<double, 3, 3>::Zero(),
             SkewSym(t0.tail(3) - tL[i].tail(3)), Eigen::Matrix<double, 3, 3>::Zero())
                .finished();

        Hi0_tilde[i] = Mm_tilde[i] * Bdot;

        // Add children contributions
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
            Hi0_tilde[i] += Bij(k, i).transpose() * Hij_tilde(k, i);
        }
    }

    // ------ C matrix ------
    // initialize C0, C0m, Cm0, Cm
    C0 = Eigen::Matrix<double, 6, 6>::Zero();
    C0m = Eigen::MatrixXd::Zero(6, n_q);
    Cm0 = Eigen::MatrixXd::Zero(n_q, 6);
    Cm = Eigen::MatrixXd::Zero(n_q, n_q);

    // Cm matrix
    // refers to equation (29)

    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            // Joints must not be fixed and links on the same branch
            if ((robot.joints[i].type != 0 && robot.joints[j].type != 0) && (robot.connectivity.branch(i, j) == 1 || robot.connectivity.branch(j, i) == 1))
            {
                // Compute Cm matrix
                if (i <= j)
                {
                    // Add children contributions
                    Eigen::Matrix<double, 6, 6> child_con = Eigen::Matrix<double, 6, 6>::Zero();
                    std::vector<int> child;
                    for (int k = 0; k < n; ++k)
                    {
                        if (robot.connectivity.child(k, j))
                        {
                            child.push_back(k);
                        }
                    }
                    for (int k : child)
                    {
                        child_con += Bij(k, i).transpose() * Hij_tilde(k, j);
                    }
                    Cm(robot.joints[i].active_q_id, robot.joints[j].active_q_id) =
                        pm.col(i).head(6).transpose() *
                        (Bij(j, i).transpose() * Mm_tilde[j] * Omegam[j] + child_con + Mdot_tilde[j]) *
                        pm.col(j).head(6);
                }

                else
                {
                    Cm(robot.joints[i].active_q_id, robot.joints[j].active_q_id) =
                        pm.col(i).head(6).transpose() *
                        (Mm_tilde[i] * Bij(i, j) * Omegam[j] + Hij_tilde(i, j) + Mdot_tilde[i]) *
                        pm.col(j).head(6);
                }
            }
        }
    }

    // C0 matrix
    // How to derive C0 matrix?

    Eigen::Matrix<double, 6, 6> child_con = Eigen::Matrix<double, 6, 6>::Zero();

    std::vector<int> child;

    for (int k = 0; k < n; ++k)
    {
        if (robot.connectivity.child_base(k))
        {
            child.push_back(k);
        }
    }

    for (int k : child)
    {
        child_con += Bi0[k].transpose() * Hi0_tilde[k];
    }

    C0 = P0.transpose() * (M0_tilde * Omega0 + child_con + Mdot0_tilde) * P0;

    // C0m matrix

    for (int j = 0; j < n; ++j)
    {
        if (robot.joints[j].type != 0)
        {
            if (j == n - 1)
            {
                C0m.col(robot.joints[j].active_q_id).head(6) =
                    P0.transpose() * (Bi0[j].transpose() * Mm_tilde[j] * Omegam[j] + Mdot_tilde[j]) * pm.col(j).head(6);
            }
            else
            {
                // Add children contributions
                Eigen::Matrix<double, 6, 6> child_con_2 = Eigen::Matrix<double, 6, 6>::Zero();

                std::vector<int> child_2;

                for (int k = 0; k < n; ++k)
                {
                    if (robot.connectivity.child(k, j))
                    {
                        child_2.push_back(k);
                    }
                }

                for (int k : child_2)
                {
                    child_con_2 += Bi0[k].transpose() * Hij_tilde(k, j);
                }

                C0m.col(robot.joints[j].active_q_id).head(6) =
                    P0.transpose() * (Bi0[j].transpose() * Mm_tilde[j] * Omegam[j] + child_con_2 + Mdot_tilde[j]) * pm.col(j).head(6);
            }
        }
    }

    // Cm0 matrix

    for (int i = 0; i < n; ++i)
    {
        if (robot.joints[i].type != 0)
        {
            Cm0.row(robot.joints[i].active_q_id).head(6) =
                pm.col(i).head(6).transpose() * (Mm_tilde[i] * Bi0[i] * Omega0 + Hi0_tilde[i] + Mdot_tilde[i]) * P0;
        }
    }
}
