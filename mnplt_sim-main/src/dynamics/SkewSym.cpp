#include "urdf2robot.h"

// Define a helper function for the skew-symmetric matrix

Eigen::Matrix<double, 3, 3> SkewSym(const Eigen::Matrix<double, 3, 1> &v)
// calculates the skew-symmetric matrix of a vector

{
    Eigen::Matrix<double, 3, 3> result;
    result << 0, -v(2), v(1),
        v(2), 0, -v(0),
        -v(1), v(0), 0;
    return result;
}