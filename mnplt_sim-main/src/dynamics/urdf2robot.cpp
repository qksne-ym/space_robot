#include "urdf2robot.h"

void urdf2robot_recursive(
    Robot &robot,
    RobotKeys &robot_keys,
    std::map<std::string, Link> &links,
    std::map<std::string, Joint> &joints,
    Joint &child_joint,
    int &link_id,
    int &joint_id,
    int &num_active_q);

void urdf2robot(std::string your_robot_file, bool verbose_flag, Robot &robot) {
  const char *filename = your_robot_file.c_str();

  tinyxml2::XMLDocument doc;  // Create an empty XML document

  if (doc.LoadFile(filename) != tinyxml2::XML_SUCCESS) {
    std::cerr << "Failed to load XML file." << std::endl;
    // exit(1);
    return;
  }

  // Get the first 'robot' element
  tinyxml2::XMLElement *robotURDF = doc.FirstChildElement("robot");

  if (!robotURDF) {
    std::cerr << "XML doesn't contain a 'robot' element." << std::endl;
    // exit(1);
    return;
  }

  // Check if there's only one robot description per URDF file
  int numRobotDescriptions = 0;

  for (tinyxml2::XMLElement *element = robotURDF; element; element = element->NextSiblingElement("robot")) {
    numRobotDescriptions++;
  }

  if (numRobotDescriptions != 1) {
    std::cerr << "URDF contains more than one robot. \
		This function only accepts a single robot description per URDF."
              << std::endl;
    // exit(1);
    return;
  }

  const char *name = robotURDF->Attribute("name");

  if (!name) {
    std::cerr << "Robot 'name' attribute not found." << std::endl;
    // exit(1);
    return;
  }

  robot.name = name;
  if (verbose_flag) {
    std::cout << "Robot name: " << robot.name << std::endl;
  }

  tinyxml2::XMLElement *linksURDF = robotURDF->FirstChildElement("link");

  tinyxml2::XMLElement *jointsURDF = robotURDF->FirstChildElement("joint");

  int robot_n_links_joints = 0;

  // Count the number of links and joints
  for (tinyxml2::XMLElement *linkURDF = linksURDF; linkURDF; linkURDF = linkURDF->NextSiblingElement("link")) {
    robot_n_links_joints++;
  }

  robot.n_links_joints = robot_n_links_joints;
  // bool verbose_flag = true; // Change this based on your needs
  if (verbose_flag) {
    std::cout << "Number of links: " << robot_n_links_joints
              << " (including the base link)" << std::endl;
  }

  std::map<std::string, Link> links;

  std::map<std::string, Joint> joints;

  // Iterate over links
  for (tinyxml2::XMLElement *linkURDF = linksURDF; linkURDF; linkURDF = linkURDF->NextSiblingElement("link")) {
    Link link;

    link.name = linkURDF->Attribute("name");

    link.transform = Eigen::Matrix4d::Identity();

    // Process inertial properties and origin
    tinyxml2::XMLElement *inertial = linkURDF->FirstChildElement("inertial");

    if (inertial) {
      tinyxml2::XMLElement *origin = inertial->FirstChildElement("origin");

      if (origin) {
        const char *xyz = origin->Attribute("xyz");

        const char *rpy = origin->Attribute("rpy");

        if (xyz) {
          sscanf(xyz, "%lf %lf %lf",
                 &link.transform(0, 3),
                 &link.transform(1, 3),
                 &link.transform(2, 3));
        }

        if (rpy) {
          double roll, pitch, yaw;
          sscanf(rpy, "%lf %lf %lf",
                 &roll,
                 &pitch,
                 &yaw);

          // generate rotation matrix from Euler angles (RPY) using Eigen library
          Eigen::AngleAxisd rollAngle(roll, Eigen::Vector3d::UnitX());

          Eigen::AngleAxisd pitchAngle(pitch, Eigen::Vector3d::UnitY());

          Eigen::AngleAxisd yawAngle(yaw, Eigen::Vector3d::UnitZ());

          link.transform.block<3, 3>(0, 0) = (yawAngle * pitchAngle * rollAngle).toRotationMatrix();

          // link.transform.block<3, 3>(0, 0) = Angles321_DCM(Eigen::Vector3d(roll, pitch, yaw)).transpose();
        }
      }

      // Process mass and inertia
      tinyxml2::XMLElement *mass = inertial->FirstChildElement("mass");

      if (mass) {
        link.mass = std::stof(mass->Attribute("value"));
      }

      tinyxml2::XMLElement *inertia = inertial->FirstChildElement("inertia");

      if (inertia) {
        link.inertia << std::stod(inertia->Attribute("ixx")),
            std::stod(inertia->Attribute("ixy")),
            std::stod(inertia->Attribute("ixz")),
            std::stod(inertia->Attribute("ixy")),
            std::stod(inertia->Attribute("iyy")),
            std::stod(inertia->Attribute("iyz")),
            std::stod(inertia->Attribute("ixz")),
            std::stod(inertia->Attribute("iyz")),
            std::stod(inertia->Attribute("izz"));
      }
    }

    // Store this link in the links map
    links[link.name] = link;
  }

  // Iterate over joints
  for (tinyxml2::XMLElement *jointURDF = jointsURDF; jointURDF; jointURDF = jointURDF->NextSiblingElement("joint")) {
    Joint joint;

    joint.name = jointURDF->Attribute("name");

    joint.type_name = jointURDF->Attribute("type");

    // Process joint type
    if (joint.type_name == "revolute" || joint.type_name == "continuous") {
      joint.type = 1;
    } else if (joint.type_name == "prismatic") {
      joint.type = 2;
    } else if (joint.type_name == "fixed") {
      joint.type = 0;
      joint.axis(0) = joint.axis(1) = joint.axis(2) = 0.0;
    } else {
      std::cerr << "Joint type '"
                << joint.type
                << "' not supported." << std::endl;
      // exit(1);
      return;
    }

    // Process origin and transformation
    tinyxml2::XMLElement *origin = jointURDF->FirstChildElement("origin");

    if (origin) {
      const char *xyz = origin->Attribute("xyz");  // the position of this joint is relative to the previous joint, not the previous link!

      const char *rpy = origin->Attribute("rpy");  // the orientation of this joint is relative to the previous joint, not the previous link!

      if (xyz) {
        sscanf(xyz, "%lf %lf %lf", &joint.transform(0, 3), &joint.transform(1, 3), &joint.transform(2, 3));
      }
      if (rpy) {
        double roll, pitch, yaw;
        sscanf(rpy, "%lf %lf %lf", &roll, &pitch, &yaw);

        // generate rotation matrix from Euler angles (RPY) using Eigen librar
        Eigen::AngleAxisd rollAngle(roll, Eigen::Vector3d::UnitX());

        Eigen::AngleAxisd pitchAngle(pitch, Eigen::Vector3d::UnitY());

        Eigen::AngleAxisd yawAngle(yaw, Eigen::Vector3d::UnitZ());

        joint.transform.block<3, 3>(0, 0) = (yawAngle * pitchAngle * rollAngle).toRotationMatrix();

        // joint.transform.block<3, 3>(0, 0) = Angles321_DCM(Eigen::Vector3d(roll, pitch, yaw)).transpose();
      }
    }

    // Process axis
    tinyxml2::XMLElement *axis = jointURDF->FirstChildElement("axis");

    if (axis) {
      sscanf(axis->Attribute("xyz"), "%lf %lf %lf", &joint.axis(0), &joint.axis(1), &joint.axis(2));
    } else if (joint.type != 0) {
      std::cerr << joint.name << " is a moving joint and requires a joint axis." << std::endl;
      return;
    }

    // Process parent link
    tinyxml2::XMLElement *parent = jointURDF->FirstChildElement("parent");

    if (parent) {
      joint.parent_link = parent->Attribute("link");
      // Store the joint name in the parent link
      // Link &parent_link = links[joint.parent_link];
      // parent_link.child_joint.push_back(joint.name);
      // links[joint.parent_link] = parent_link;
      links[joint.parent_link].child_joint.push_back(joint.name);
    }

    // Process child link
    tinyxml2::XMLElement *child = jointURDF->FirstChildElement("child");

    if (child) {
      joint.child_link = child->Attribute("link");

      // Store the joint name in the child link
      // Link &child_link = links[joint.child_link];
      // child_link.parent_joint = joint.name;
      // links[joint.child_link] = child_link;
      links[joint.child_link].parent_joint = joint.name;
    }

    // Correct homogeneous transformation
    if (!joint.parent_link.empty()) {
      joint.transform = links[joint.parent_link].transform.inverse() * joint.transform;
    }

    // Store this joint in the joints map
    joints[joint.name] = joint;
  }

  // Find the base link
  std::string base_link;

  for (const auto &link_entry : links) {
    if (link_entry.second.parent_joint.empty()) {
      base_link = link_entry.first;
      break;
    }
  }

  if (base_link.empty()) {
    std::cerr << "Robot has no single base link!" << std::endl;
    // exit(1);
    return;
  }

  // create a map of link names to link ids,
  // a map of joint names to joint ids,
  // and a map of joint names to active_q_ids using the robot keys struct
  RobotKeys robot_keys;

  // remove the base link from the number of total links
  robot.n_links_joints--;

  // resize the robot links and joints
  // Note: the following two lines are indeed necessary!
  // otherwise, there will be a segmentation fault with respect to the following code in recursive function
  // robot.joints[joint_id].id = joint_id; robot.joints[joint_id].type = child_joint.type;
  robot.links.resize(robot.n_links_joints);

  robot.joints.resize(robot.n_links_joints);

  // save base link
  Link clink = links[base_link];

  robot.base_link.mass = clink.mass;

  robot.base_link.inertia = clink.inertia;

  robot.base_link.transform = clink.transform;

  // assign base ID
  robot_keys.link_id[base_link] = -1;

  int num_link = 0;

  int num_joint = 0;

  int num_active_q = 0;

  // Recursively scan through the tree structure
  for (const auto &child_joint_name : clink.child_joint) {
    urdf2robot_recursive(robot, robot_keys, links, joints, joints[child_joint_name], num_link, num_joint, num_active_q);
  }

  // populate number of joint variables
  robot.num_active_q = num_active_q;
  // if (verbose_flag)
  // {
  // 	std::cout << "Number of active joints: " << num_active_q << std::endl;
  // }

  // set robot connectivity
  robot.set_connectivity();

  // // print robot info
  // if (verbose_flag)
  // {
  // 	robot.print_info();
  // }
}