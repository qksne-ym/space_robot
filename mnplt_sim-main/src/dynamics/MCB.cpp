#include "urdf2robot.h"

// Define a helper function for the transpose of a 6x6 matrix
Matrix6d Transpose(const Matrix6d &mat) {
  Matrix6d result = mat.transpose();
  return result;
}

void MCB(const Robot &robot,
         const Eigen::Matrix3d &inertia_base,
         const std::vector<Eigen::Matrix3d> &projected_inertias,
         const Eigen::Matrix<Eigen::Matrix<double, 6, 6>, Eigen::Dynamic, Eigen::Dynamic> &Bij,
         const std::vector<Matrix6d> &Bi0,
         Matrix6d &M0_tilde,
         std::vector<Matrix6d> &Mm_tilde)

// compute the mass matrix of composite body.
// When calling this function, the user should initialize M0_tilde and Mm_tilde in the main function.
// That is, M0_tilde and Mm_tilde represent the mass and inertia properties
// of the system comprising of (n -i + 1) rigidly connected bodies, namely, bodies #i ..... #n
//
// This part refers to formulas 23a and 23b in the paper
// "Dynamics of Serial Multibody Systems Using the Decoupled Natural Orthogonal Complement Matrices"
//
//  :parameters:
//    * inertia_base -- Base-link inertia matrix, projected in the inertial CCS -- as a [3x3] matrix.
//    * projected_inertias -- Links inertia matrices, projected in the inertial CCS -- as a vector of [3x3] matrices.
//    * Bij -- Twist-propagation matrix (for manipulator i>0 and j>0) -- as a [6*n x 6*n] matrix.
//    * Bi0 -- Twist-propagation matrix (for i>0 and j=0) -- as a vector of [6x6] matrices.
//
//  :return:
//    * M0_tilde -- Base-link mass composite body matrix -- as a Matrix6d.
//    * Mm_tilde -- Manipulator mass composite body matrix -- as a vector of Matrix6d.

{
  // Number of links and joints
  int n = robot.num_active_q;

  // initialize Mm_tilde
  Mm_tilde.resize(n);
  // set all values of Mm_tilde to zero
  for (int i = 0; i < n; i++)
    Mm_tilde[i] = Matrix6d::Zero();

  // initialize M0_tilde
  M0_tilde = Matrix6d::Zero();

  // Backwards recursion

  for (int i = n - 1; i >= 0; --i) {
    // Initialize M tilde
    Mm_tilde[i].block<3, 3>(0, 0) = projected_inertias[i];

    Mm_tilde[i].block<3, 3>(3, 3) = robot.links[i].mass * Eigen::Matrix3d::Identity();

    // Add children contributions

    std::vector<int> child;

    for (int j = 0; j < n; ++j) {
      if (robot.connectivity.child(j, i)) {
        child.push_back(j);
      }
    }

    for (int j : child) {
      // Mm_tilde[i] += Transpose(Bij(j, i)) * Mm_tilde[j] * Bij(j, i);
      Mm_tilde[i] += Bij(j, i).transpose() * Mm_tilde[j] * Bij(j, i);
    }
  }

  // Base-link M tilde

  M0_tilde.block<3, 3>(0, 0) = inertia_base;

  M0_tilde.block<3, 3>(3, 3) = robot.base_link.mass * Eigen::Matrix3d::Identity();

  // Add children contributions

  std::vector<int> child_base;

  for (int j = 0; j < n; ++j) {
    if (robot.connectivity.child_base(j)) {
      child_base.push_back(j);
    }
  }
  for (int j : child_base) {
    // M0_tilde += Transpose(Bi0[j]) * Mm_tilde[j] * Bi0[j];
    M0_tilde += Bi0[j].transpose() * Mm_tilde[j] * Bi0[j];
  }
}