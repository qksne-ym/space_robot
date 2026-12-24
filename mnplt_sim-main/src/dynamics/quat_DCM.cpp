#include "urdf2robot.h"


Eigen::Matrix3d quat_DCM(const Eigen::Vector4d &q)
{
    // q = [q1;q2;q3;q4] -> With q4 being the scalar part of the quaternion.
    Eigen::Quaterniond quaternion(q(3), q(0), q(1), q(2));
    Eigen::Matrix3d dcm = quaternion.toRotationMatrix();
    return dcm.transpose();
}

// Matrix3d quat_DCM_test(const Vector4d &q)
// {
//     // the following code is derived from original SPART matlab code

//     Matrix3d dcm_2;

//     dcm_2 << 1 - 2 * (q(1) * q(1) + q(2) * q(2)), 2 * (q(0) * q(1) + q(2) * q(3)), 2 * (q(0) * q(2) - q(1) * q(3)),
//         2 * (q(1) * q(0) - q(2) * q(3)), 1 - 2 * (q(0) * q(0) + q(2) * q(2)), 2 * (q(1) * q(2) + q(0) * q(3)),
//         2 * (q(2) * q(0) + q(1) * q(3)), 2 * (q(2) * q(1) - q(0) * q(3)), 1 - 2 * (q(0) * q(0) + q(1) * q(1));
    
//     return dcm_2;

// }

// int main()
// {
//     Vector4d q;
//     q << 0.258819, 0, 0, 0.9659258;

//     Matrix3d dcm = quat_DCM(q);
//     Matrix3d dcm_2 = quat_DCM_test(q);

//     std::cout << "dcm = " << std::endl
//               << dcm << std::endl;

//     std::cout << "dcm_2 = " << std::endl
//               << dcm_2 << std::endl;
    
//     return 0;
// }