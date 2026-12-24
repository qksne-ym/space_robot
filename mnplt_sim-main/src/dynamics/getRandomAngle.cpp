
#define _USE_MATH_DEFINES 

#include "urdf2robot.h"


// Function to generate a random angle between -pi and pi
double getRandomAngle()
{
    return -M_PI + 2 * M_PI * getRandom(0.0, 1.0);
}