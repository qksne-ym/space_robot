#ifndef SERIAL_DH_ROBOT_H
#define SERIAL_DH_ROBOT_H

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <eigen3/Eigen/Dense>


typedef Eigen::Matrix<double, 6, 6> Matrix6d;
typedef Eigen::Matrix<double, 6, 1> Vector6d;


double getRandom(double min, double max);
double getRandomAngle();
Eigen::Matrix3d Angles321_DCM(const Eigen::Vector3d &Angles);


struct Variables
{
    Eigen::Vector3d r0;
    Eigen::Matrix3d R0;
    Eigen::VectorXd qm;
    Eigen::VectorXd um;
    Eigen::VectorXd um_dot;

    Vector6d u0;
    Vector6d u0_dot;
    
    Vector6d wF0;
    std::vector<Vector6d> wFm;
    Vector6d tauq0;
    Eigen::VectorXd tauqm;

};


struct DHParameters
{
    double d;
    double alpha;
    double a;
    double theta;

};

struct Joint_Link_Data
{
    int type; // ype of joint. 0 for fixed, 1 for a revolute joint, 2 for a prismatic joint.
    double mass; // Mass of the link.
    DHParameters DH; // Denavit–Hartenberg parameters.
    Eigen::Vector3d b; // Vector from the Center-of-Mass of the link to the next joint in the local frame.
    Eigen::Matrix3d inertia; // Inertia matrix of the link.
};

struct EndEffector
{
    double theta;
    double d;
};

struct BaseData
{
    double mass;
    Eigen::Matrix4d T_L0_J1;  // Homogeneous transformation matrix from the base to the first joint.
    Eigen::Matrix3d inertia;  // Inertia matrix of the base.
};

class DH_robot
{
public:
    int n;
    std::vector<Joint_Link_Data> man;
    EndEffector EE;
    BaseData base;

    DH_robot()
    {
        // n = getRandom(1, 10);
        // n = 3;
        // n = 1;
        n = 2;

        // set the size of man
        man.resize(n);

        for (int i = 0; i < n; ++i)
        {
            Joint_Link_Data joint_link;
            // joint_link.type = rand() % 2 + 1;
            joint_link.type = 1;

            joint_link.DH.d = getRandom(0.0, 1.0);
            joint_link.DH.alpha = -M_PI / 2 + M_PI * getRandom(0.0, 1.0);
            joint_link.DH.a = getRandom(0.0, 1.0);
            joint_link.DH.theta = 0;
            joint_link.b << getRandom(0.0, 1.0), getRandom(0.0, 1.0), getRandom(0.0, 1.0);
            joint_link.mass = 3 * getRandom(0.0, 1.0);
            joint_link.inertia << getRandom(0.0, 1.0) / 5, 0, 0,
                0, getRandom(0.0, 1.0) / 5, 0,
                0, 0, getRandom(0.0, 1.0) / 5;

            // man.push_back(joint_link);
            man[i] = joint_link;

            // print man[i].type
            std::cout << man[i].type << std::endl;
            

        }

        EE.theta = 0;
        EE.d = 0;

        Eigen::Vector3d angles;
        angles << getRandomAngle(), getRandomAngle(), getRandomAngle();
        Eigen::Matrix3d DCM = Angles321_DCM(angles);

        // data.base.T_L0_J1=[Angles321_DCM(Angles),[1;0;0];zeros(1,3),1];
        Eigen::Matrix4d T_L0_J1 = Eigen::Matrix4d::Zero();
        T_L0_J1.block<3, 3>(0, 0) = DCM; // set the rotation matrix

        // Eigen::Vector3d translation;
        // translation << getRandom(0.0, 1.0), getRandom(0.0, 1.0), getRandom(0.0, 1.0);

        // set translation as 1, 0, 0
        Eigen::Vector3d translation;
        translation << 1, 0, 0;

        T_L0_J1.block<3, 1>(0, 3) = translation; // Set the translation vector
        T_L0_J1(3, 3) = 1;                       // set the last element to 1
        base.T_L0_J1 = T_L0_J1;

        base.mass = 10 * getRandom(0.0, 1.0);
        // base.I = {getRandom(0.0, 1.0) / 5, getRandom(0.0, 1.0) / 5, getRandom(0.0, 1.0) / 5};
        base.inertia << getRandom(0.0, 1.0) / 5, 0, 0,
            0, getRandom(0.0, 1.0) / 5, 0,
            0, 0, getRandom(0.0, 1.0) / 5;

    }
};



#endif // SERIAL_DH_ROBOT_H