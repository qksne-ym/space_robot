// Take the address of public functions as declared in the header. Compare
// these symbols with the object files instead of testing only main's subset.
#include "urdf2robot.h"
#define CHECK(name) auto* volatile probe_##name = &name
CHECK(load_serialDHrobot); CHECK(load_serial_urdfrobot); CHECK(urdf2robot);
CHECK(Euler_DCM); CHECK(euler2qua); CHECK(quaternion_derivative); CHECK(pinv_eigen_based);
CHECK(exp_SO3); CHECK(SkewSym); CHECK(Transpose); CHECK(Kinematics); CHECK(DiffKinematics);
CHECK(Velocities); CHECK(Jacob); CHECK(NOC); CHECK(project_inertia); CHECK(project_inertias);
CHECK(MCB); CHECK(GIM); CHECK(CIM); CHECK(GIM_NOC); CHECK(Jacobdot); CHECK(NOCdot);
CHECK(CIM_NOC); CHECK(Accelerations); CHECK(ID); CHECK(Floating_ID); CHECK(FD); CHECK(center_of_mass);
int main() { return 0; }
