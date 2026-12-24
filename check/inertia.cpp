// A valid frame rotation preserves the eigenvalues of a rigid body's inertia.
#include "dynamic_wrapper.h"
#include "controller.h"
#include <iomanip>
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  Robot r;
  r.num_active_q = r.n_links_joints = 0;
  urdf2robot(argv[1], false, r);
  if (r.num_active_q != 14) return 2;
  mnplt::Wrapper w;
  w.init(r);
  mnplt::control_callback = mnplt::conctrl;
  mnplt::act_dyn_callback = [](const Robot&, mnplt::Wrapper&) {};
  // At t=0 both commands and all velocities vanish.
  mnplt::step(r,w);
  std::cout << "joint,relative_inertia_error,reference_trace,original_trace\n";
  for(int i=0; i<r.n_links_joints; ++i) {
    Eigen::Matrix3d expected = w.RL[i] * r.links[i].inertia * w.RL[i].transpose();
    const auto& got = w.Im_inertialCCS[i];
    std::cout << r.joints[i].name << "," << std::setprecision(10)
              << (got - expected).norm()/expected.norm() << ","
              << expected.trace() << "," << got.trace() << "\n";
  }
}
