#include "urdf2robot.h"

Eigen::Matrix<double, 3, 3> project_inertia(Eigen::Matrix<double, 3, 3> inertia, Eigen::Matrix<double, 4, 4> transform)
{
    Eigen::Matrix<double, 3, 3> R = transform.block(0, 0, 3, 3);

    Eigen::Matrix<double, 3, 3> inertia_proj = R * inertia * R.transpose();

    return inertia_proj;
}

void project_inertias(
    const std::vector<Eigen::Matrix<double, 3, 3>> &link_inertias,
    const std::vector<Eigen::Matrix<double, 4, 4>> &link_transforms,
    std::vector<Eigen::Matrix<double, 3, 3>> &projected_inertias)

//  Projects the link inertias in the inertial CCS.
//  :parameters:
//    * link_inertias -- the inertia matrices of the links in the base-link CCS -- [3x3xn] matrix.
//    * link_transforms -- the transformation matrices of the links with respect to the inertial CCS -- [4x4xn] matrix.
//  :return:
//    * projected_inertias -- Links (include the base) inertia matrices, projected in the inertial CCS -- as a [3x3xn] matrix.

{
    if (link_inertias.size() != link_transforms.size())
    {
        std::cerr << "Error: Number of link inertias and transforms must be the same." << std::endl;
    }

    int n = link_inertias.size();
    projected_inertias.resize(n);

    Eigen::Matrix<double, 3, 3> transformed_inertia = Eigen::Matrix<double, 3, 3>::Zero();

    for (int i = 0; i < n; ++i)
    {
        transformed_inertia = project_inertia(link_inertias[i], link_transforms[i]);
        projected_inertias[i] = transformed_inertia;
    }
}

// Eigen::Matrix<double, 3, 3> project_inertia(Eigen::Matrix<double, 3, 3> inertia, Eigen::Matrix<double, 3, 3> transform)
// {
//     // Eigen::Matrix<double, 3, 3> R = transform;
//     Eigen::Matrix<double, 3, 3> inertia_proj = transform * inertia * transform.transpose();

//     return inertia_proj;
// }

// void project_inertias(const std::vector<Eigen::Matrix<double, 3, 3>> &link_inertias,
//          const std::vector<Eigen::Matrix<double, 3, 3>> &RL,
//          std::vector<Eigen::Matrix<double, 3, 3>> &projected_inertias
//          )

// //  Projects the link inertias in the inertial CCS.
// //  :parameters:
// //    * link_inertias -- the inertia matrices of the links in the base-link CCS -- [3x3xn] matrix.
// //    * link_transforms -- the transformation matrices of the links with respect to the inertial CCS -- [4x4xn] matrix.
// //  :return:
// //    * projected_inertias -- Links (include the base) inertia matrices, projected in the inertial CCS -- as a [3x3xn] matrix.

// {
//     if (link_inertias.size() != RL.size())
//     {
//         std::cerr << "Error: Number of link inertias and transforms must be the same." << std::endl;
//     }

//     int n = link_inertias.size();

//     projected_inertias.resize(n);

//     for (size_t i = 0; i < link_inertias.size(); ++i)
//     {
//         // Eigen::Matrix<double, 3, 3> transformed_inertia = project_inertia(link_inertias[i], RL[i]);
//         // projected_inertias[i] = transformed_inertia;
//         projected_inertias[i] = project_inertia(link_inertias[i], RL[i]);

//     }
// }
