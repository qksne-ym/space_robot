#include "urdf2robot.h"

void Jacob(
    const Robot &robot,
    const Eigen::Matrix<double, 3, 1> &rp,
    const Eigen::Matrix<double, 3, 1> &r0,
    const std::vector<Eigen::Matrix<double, 3, 1>> &rL,
    const Eigen::Matrix<double, 6, 6> &P0,
    const Eigen::MatrixXd &pm,
    const int rp_link_index,
    Eigen::Matrix<double, 6, 6> &J0,
    Eigen::MatrixXd &Jm)

// Computes the geometric Jacobian of a point of interest `p` on link `i`.
// :parameters:
//   * rp -- Position of the point of interest, projected in the inertial CCS -- [3x1].
//   * r0 -- Position of the base-link, projected in the inertial CCS -- [3x1].
//   * rL -- Positions of the links, projected in the inertial CCS -- as a vector of [3x1] matrices.
//   * P0 -- Base-link twist-propagation "vector" -- as a [6x6] matrix.
//   * pm -- Manipulator twist-propagation "vector" -- as a [6xn] matrix.
//   * i -- Link id where the point `p` is located -- int 0 to n_links-1.
//   * robot -- Robot model (see :doc:`/Tutorial_Robot`).
//
// :return:
//   * J0 -- Base-link geometric Jacobian -- [6 x 6].
//   * Jm -- Manipulator geometric Jacobian -- [6 x num_active_q].
//

{
    // Base-link Jacobian
    J0 = (Eigen::Matrix<double, 6, 6>() << Eigen::Matrix<double, 3, 3>::Identity(), Eigen::Matrix<double, 3, 3>::Zero(),
          SkewSym(r0 - rp), Eigen::Matrix<double, 3, 3>::Identity())
             .finished() *
         P0;

    // Initialize Jm with zeros
    Jm = Eigen::MatrixXd::Zero(6, robot.num_active_q);

    // Iterate through all "previous" joints
    int joints_num = 0;

    // for (int j = 0; j < i; j++)
    for (int j = 0; j <= rp_link_index; j++) 
    {
        // If joint is not fixed
        if (robot.joints[j].type != 0)
        {
            if (robot.connectivity.branch(rp_link_index, j) == 1) // If joint is in the branch
            {
                Jm.block<6, 1>(0, robot.joints[j].active_q_id) =
                    ((Eigen::Matrix<double, 6, 6>() << Eigen::Matrix<double, 3, 3>::Identity(), Eigen::Matrix<double, 3, 3>::Zero(),
                      SkewSym(rL[j] - rp), Eigen::Matrix<double, 3, 3>::Identity())
                         .finished() *
                     pm.block<6, 1>(0, j));
            }
            else
            {
                // zero
                Jm.block<6, 1>(0, robot.joints[j].active_q_id) = Eigen::MatrixXd::Zero(6, 1);
            }
            joints_num++;
        }
        else
        {
        }
    }
}
