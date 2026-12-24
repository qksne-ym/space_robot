#include "urdf2robot.h"

void urdf2robot_recursive(
    Robot &robot,
    RobotKeys &robot_keys,
    std::map<std::string, Link> &links,
    std::map<std::string, Joint> &joints,
    Joint &child_joint,
    int &link_id,
    int &joint_id,
    int &num_active_q)

{
  // Copy the elements of child joint to the robot
  robot.joints[joint_id].id = joint_id;
  robot.joints[joint_id].type = child_joint.type;

  // Store the link and joint ids in the robot keys
  robot_keys.link_id[child_joint.child_link] = link_id;
  robot_keys.joint_id[child_joint.name] = joint_id;

  if (child_joint.type) {
    robot.joints[joint_id].active_q_id = num_active_q;
    robot_keys.active_q_id[child_joint.name] = num_active_q;
    num_active_q++;
  } else {
    robot.joints[joint_id].active_q_id = -1;
  }

  robot.joints[joint_id].name = child_joint.name;
  robot.joints[joint_id].parent_link = robot_keys.link_id[child_joint.parent_link];
  robot.joints[joint_id].child_link = link_id;
  robot.joints[joint_id].axis = child_joint.axis;
  robot.joints[joint_id].transform = child_joint.transform;

  // Copy the elements of the child link to the robot
  robot.links[link_id].id = link_id;
  robot.links[link_id].parent_joint = joint_id;
  robot.links[link_id].transform = links[child_joint.child_link].transform;
  robot.links[link_id].mass = links[child_joint.child_link].mass;
  robot.links[link_id].inertia = links[child_joint.child_link].inertia;

  link_id++;
  joint_id++;

  if (links[child_joint.child_link].child_joint.empty()) {
    return;
  } else {
    // Recursively call the function for the child link
    for (const auto &child_joint_name : links[child_joint.child_link].child_joint) {
      urdf2robot_recursive(robot, robot_keys, links, joints, joints[child_joint_name],
                           link_id, joint_id, num_active_q);
    }
  }
}
