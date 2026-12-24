#include <algorithm>
#include <iomanip>
#include <limits>

#include "controller.h"
#include "dynamic_wrapper.h"

double motor_J = 1.0;
double stiffness = 100.0;

void actDyn(const Robot &r, mnplt::DynData &w) {
  for (int i = 0; i < r.num_active_q; i++) {
    w.actuator_state[i][0] +=
        (w.ctrl[i] + stiffness * (w.qm[i] - w.actuator_state[i][1])) / motor_J *
        w.time_step;
    w.actuator_state[i][1] += w.actuator_state[i][0] * w.time_step;
  }
}

int main(int argc, char **argv) {
#ifdef SIM_USE_ROS
  rclcpp::init(argc, argv);
#endif
  if (argc < 2) {
    std::cout << "Too few args." << std::endl;
    return 1;
  }

  // create a wrapper of whole system
  mnplt::Wrapper w;
  Robot robot;
  //*************************** load urdf robot
  //***************************************
  urdf2robot(argv[1], false, robot);

  w.init(robot);

#ifdef SIM_USE_ROS
  mnplt::JointStatePublisher pub;
#endif

  mnplt::control_callback = mnplt::conctrl;

  mnplt::act_dyn_callback = actDyn;

  std::ofstream ee_pos_txt("ee_pos.txt");

  std::ofstream com_txt("com.txt");

  std::ofstream qm_txt("qm.txt");

  std::ofstream base_pos_txt("base_pos.txt");

  std::ofstream act_txt("act.txt");

  // simulate loop
  std::cout << "Start simulate loop." << std::endl;

  // double last_time = 0.0;

#ifdef SIM_USE_ROS
  while (rclcpp::ok()) {
#else
  while (true) {
#endif
    mnplt::step(robot, w);
#ifdef SIM_USE_ROS
    pub.publish(robot, w);
#endif
    std::cout << "===" << w.time << std::endl;
    act_txt << w.time << "," << w.actuator_state[0][1] << ","
            << w.actuator_state[1][1] << "," << w.actuator_state[2][1] << ","
            << w.actuator_state[3][1] << std::endl;
    // std::cout << "---" << w.time
    //           << "::" << center_of_mass(robot, w.r0, w.rL).transpose()
    //           << std::endl;
    // std::cout << "===" << w.time << "::" << w.taum << std::endl;
    com_txt << w.time << "," << std::fixed << std::setprecision(12)
            << center_of_mass(robot, w.r0, w.rL)[0] << std::defaultfloat << ","
            << center_of_mass(robot, w.r0, w.rL)[1] << ","
            << center_of_mass(robot, w.r0, w.rL)[2] << std::endl;
    qm_txt << w.time;
    for (int i = 0; i < w.qm.size(); i++) qm_txt << "," << w.qm[i];
    qm_txt << std::endl;
    ee_pos_txt << w.time << "," << w.rL.back()[0] << "," << w.rL.back()[1]
               << "," << w.rL.back()[2] << std::endl;
    base_pos_txt << w.time << "," << w.r0[0] << "," << w.r0[1] << "," << w.r0[2]
                 << std::endl;
    // std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }

#ifdef SIM_USE_ROS
  rclcpp::shutdown();
#endif

  return 0;
}