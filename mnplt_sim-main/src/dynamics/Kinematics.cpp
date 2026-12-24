#include "urdf2robot.h"

void Kinematics(
    const Robot &robot,
    const Eigen::Matrix<double, 3, 3> &R0,
    const Eigen::Matrix<double, 3, 1> &r0,
    const Eigen::VectorXd &qm,
    std::vector<Eigen::Matrix<double, 3, 3>> &RJ,
    std::vector<Eigen::Matrix<double, 3, 3>> &RL,
    std::vector<Eigen::Matrix<double, 3, 1>> &rJ,
    std::vector<Eigen::Matrix<double, 3, 1>> &rL,
    std::vector<Eigen::Matrix<double, 3, 1>> &e,
    std::vector<Eigen::Matrix<double, 3, 1>> &g)

//  Computes the kinematics -- positions and orientations -- of the multibody system.
//
//  :parameters:
//    * R0 -- Rotation matrix from the base-link CCS to the inertial CCS -- Matrix3d
//    * r0 -- Position of the base-link center-of-mass with respect to the origin of the inertial frame, projected in the inertial CCS -- Vector3d
//    * qm -- Displacements of the active joints, in radian, not in degree unit -- VectorXd
//    * robot -- Robot model (see :doc:`/Tutorial_Robot`).
//
//  :return:
//    * RJ -- Joints CCS 3x3 rotation matrices with respect to the inertial CCS  -- as a vector of Matrix3d.
//    * RL -- Links CCS 3x3 rotation matrices with respect to the inertial CCS -- as a vector of Matrix3d.
//    * rJ -- Positions of the joints, projected in the inertial CCS -- as a vector of Vector3d.
//    * rL -- Positions of the links, projected in the inertial CCS -- as a vector of Vector3d.
//    * e -- Joint rotation/sliding axes, projected in the inertial CCS -- as a vector of Vector3d.
//    * g -- Vector from the origin of the ith joint CCS to the origin of the ith link CCS, projected in the inertial CCS -- as a vector of Vector3d.
//
//  Remember that all the ouput magnitudes are projected in the **inertial frame**.
//
//  Examples on how to retrieve the results from a specific link/joint:
//
//    To retrieve the position of the ith link: ``rL[i]``.
//
//    To retrieve the rotation matrix of the ith joint: ``RJ[i]``.
//

{
    // Number of links and joints
    int n = robot.n_links_joints;

    // Homogeneous transformation matrices
    std::vector<Eigen::Matrix<double, 4, 4>> TJ(n); // Joint CCS
    std::vector<Eigen::Matrix<double, 4, 4>> TL(n); // Link CCS

    // Base-link
    Eigen::Matrix<double, 4, 4> T0;
    T0.block<3, 3>(0, 0) = R0;
    T0.block<3, 1>(0, 3) = r0;
    T0.row(3) << 0, 0, 0, 1;

    // Forward kinematics recursion
    for (int i = 0; i < n; ++i)
    {
        // Joint kinematics (homogeneous transformation matrix)
        if (robot.joints[i].parent_link == -1)
        {
            TJ[robot.joints[i].id] = T0 * robot.joints[i].transform;
        }
        else
        {
            TJ[robot.joints[i].id] = TL[robot.joints[i].parent_link] * robot.joints[i].transform;
            // robot.joints[i].transform is the transformation matrix from the parent link to tthe ith joint
        }

        // Transformation due to current joint variable
        Eigen::Matrix<double, 4, 4> T_qm;

        if (robot.joints[i].type == 1)
        {
            // Revolute
            T_qm = T_qm.Identity();

            // Implement rotation for revolute joint
            // construct a rotation matrix from an angle-axis representation
            Eigen::AngleAxisd rotation_vector(qm[robot.joints[i].active_q_id], robot.joints[i].axis);

            Eigen::Matrix<double, 3, 3> rotation_matrix = rotation_vector.toRotationMatrix();

            // assign the rotation matrix to T_qm
            T_qm.block<3, 3>(0, 0) = rotation_matrix;

            // alternative method, using the self-defined Euler_DCM function
            // T_qm.block<3, 3>(0, 0) = Euler_DCM(robot.joints[i].axis, qm[robot.joints[i].active_q_id]).transpose();
            T_qm.block<3, 1>(0, 3) << 0, 0, 0;
            T_qm.row(3) << 0, 0, 0, 1;
        }
        else if (robot.joints[i].type == 2)
        {
            // Prismatic
            T_qm = T_qm.Identity();

            // Implement translation for prismatic joint
            T_qm.block<3, 3>(0, 0) = Eigen::Matrix<double, 3, 3>::Zero();
            T_qm.block<3, 1>(0, 3) = robot.joints[i].axis * qm[robot.joints[i].active_q_id];
            T_qm.row(3) << 0, 0, 0, 1;
        }
        else
        {
            // Fixed
            T_qm = T_qm.Identity();
        }

        // Link Kinematics (homogeneous transformation matrix)
        // RobotLink clink = robot.links[robot.joints[i].child_link];
        TL[robot.links[robot.joints[i].child_link].id] =
            TJ[robot.links[robot.joints[i].child_link].parent_joint] * T_qm * robot.links[robot.joints[i].child_link].transform;
    }

    // Format rotation matrices, link positions, joint axis, and other geometric quantities
    for (int i = 0; i < n; ++i)
    {
        RJ[i] = TJ[i].block<3, 3>(0, 0);

        rJ[i] = TJ[i].block<3, 1>(0, 3);

        e[i] = RJ[i] * robot.joints[i].axis;
    }

    for (int i = 0; i < n; ++i)
    {
        RL[i] = TL[i].block<3, 3>(0, 0);

        rL[i] = TL[i].block<3, 1>(0, 3);

        g[i] = rL[i] - rJ[robot.links[i].parent_joint];
    }
}