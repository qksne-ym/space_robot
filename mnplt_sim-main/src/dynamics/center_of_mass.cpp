#include "urdf2robot.h"

Eigen::Vector3d center_of_mass(const Robot &robot,
                               const Eigen::Vector3d &r_base,
                               const std::vector<Eigen::Vector3d> &r_links) {
  Eigen::Vector3d r_com;
  Eigen::Vector3d r_com_sum = r_base * robot.base_link.mass;
  double m_sum = robot.base_link.mass;

  for (int i = 0; i < robot.n_links_joints; i++) {
    r_com_sum += r_links[i] * robot.links[i].mass;
    m_sum += robot.links[i].mass;
  }
  r_com = r_com_sum / m_sum;
  return r_com;
}
