#include "urdf2robot.h"

void Velocities(
    const Robot &robot,
    const std::vector<Eigen::Matrix<double, 6, 6>> &Bi0,
    const Eigen::Matrix<Eigen::Matrix<double, 6, 6>, Eigen::Dynamic, Eigen::Dynamic> &Bij,
    const Eigen::Matrix<double, 6, 6> &P0,
    const Eigen::MatrixXd &pm,
    const Eigen::Matrix<double, 6, 1> &u0,
    const Eigen::VectorXd &um,
    Eigen::Matrix<double, 6, 1> &t0,
    std::vector<Eigen::Matrix<double, 6, 1>> &tL)

// Computes the base link and manipulator twists.
// :parameters:
//   * Bij -- Twist-propagation matrix (for manipulator i>0 and j>0) -- as a [6x6xn] matrix.
//   * Bi0 -- Twist-propagation matrix (for i>0 and j=0) -- as a [6x6xn] matrix.
//   * P0 -- Base-link twist-propagation "vector" -- as a [6x6] matrix.
//   * pm -- Manipulator twist-propagation "vector" -- as a [6xn] matrix.
//   * u0 -- Base-link velocities [\omega, rdot].
//           The angular velocity is projected in the body-fixed CCS,
//           while the linear velocity is projected in the inertial CCS -- [6x1].
//   * um -- Joint velocities -- [n_q x 1].
//
// :return:
//   * t0 -- Base-link twist [\omega,rdot], projected in the inertial CCS -- as a Eigen::Matrix<double, 6,  1>.
//   * tL -- Manipulator twist [\omega,rdot], projected in the inertial CCS -- as a vector of Eigen::Matrix<double, 6,  1>.
//

{
    // Number of links and joints
    int n = robot.n_links_joints;

    // // Pre-allocate tL
    tL.resize(n);

    // Base-link
    t0 = P0 * u0;

    // Forward recursion to obtain the twist
    for (int i = 0; i < n; ++i)
    {
        if (robot.joints[i].parent_link == -1)
        {
            // First link
            tL[i] = Bi0[i] * t0;
        }
        else
        {
            // Rest of the links
            tL[i] = Bij(i, robot.joints[i].parent_link) * tL[robot.joints[i].parent_link];
        }

        // Add joint contribution
        if (robot.joints[i].type != 0)
        {
            tL[i] += pm.col(i) * um(robot.joints[i].active_q_id);
        }
    }
}