
#define _USE_MATH_DEFINES 

#include "urdf2robot.h"


// Function to generate a random double between min and max
double getRandom(double min, double max)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dis(min, max);
    return dis(gen);
}
