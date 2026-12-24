#include "urdf2robot.h"

Eigen::Matrix3d Angles321_DCM(const Eigen::Vector3d &Angles)
// please note that the input Angles are in radian, not in degree unit
// note that the result is the direction cosine matrix (DCM) transforming a vector from the inertial frame to the body frame
// first rotate about the x-axis by an angle phi,
// then rotate about the y-axis by an angle theta,
// and finally rotate about the z-axis by an angle psi. All rotations are about the fixed frame.
{
    // Euler angles [x-phi, y-theta, z-psi]
    double phi = Angles(0);
    double theta = Angles(1);
    double psi = Angles(2);

    Eigen::Matrix3d DCM;

    DCM << cos(theta) * cos(psi), cos(theta) * sin(psi), -sin(theta),
        sin(phi) * sin(theta) * cos(psi) - cos(phi) * sin(psi), sin(phi) * sin(theta) * sin(psi) + cos(phi) * cos(psi), sin(phi) * cos(theta),
        cos(phi) * sin(theta) * cos(psi) + sin(phi) * sin(psi), cos(phi) * sin(theta) * sin(psi) - sin(phi) * cos(psi), cos(phi) * cos(theta);

    return DCM;
}

// int main()
// {
//     Eigen::Vector3d Angles(0.1, 0.2, 0.3); // Example Euler angles [x-phi, y-theta, z-psi]
//     Eigen::Matrix3d DCM = Angles321_DCM(Angles);

//     std::cout << "Direction Cosine Matrix (DCM):\n"
//               << DCM << std::endl;

//     return 0;
// }
