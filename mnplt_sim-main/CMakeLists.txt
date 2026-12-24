cmake_minimum_required(VERSION 3.8)
project(mnplt_sim)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# improve computing speed
# add_compile_options(-O3)
# set(CMAKE_BUILD_TYPE Release)


option(USE_ROS "use ROS or not" OFF)


if(USE_ROS)

message("-- use ROS")
add_definitions(-DSIM_USE_ROS)

# find dependencies
find_package(ament_cmake REQUIRED)
# uncomment the following section in order to fill in
# further dependencies manually.
# find_package(<dependency> REQUIRED)
find_package(rclcpp REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)


if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()


include_directories(include)

aux_source_directory(src SOURCES)
aux_source_directory(src/dynamics DYNAMICS_SRC)

list(REMOVE_ITEM SOURCES src/test.cc)
list(REMOVE_ITEM SOURCES src/mnplt_sim_api.cc)

add_executable(${PROJECT_NAME}_node ${SOURCES} ${DYNAMICS_SRC} src/wrapper/dynamic_wrapper.cpp)
target_link_libraries(${PROJECT_NAME}_node m tinyxml2)
ament_target_dependencies(${PROJECT_NAME}_node rclcpp tf2 tf2_ros geometry_msgs sensor_msgs)


install(
  TARGETS ${PROJECT_NAME}_node
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY launch config model
  DESTINATION share/${PROJECT_NAME}
)


ament_package()

else(USE_ROS)

# improve computing speed
add_compile_options(-O3)

include_directories(include)

aux_source_directory(src/dynamics DYNAMICS_SRC)

add_executable(${PROJECT_NAME} 
               src/main.cc
               src/controller.cc
               ${DYNAMICS_SRC} src/wrapper/dynamic_wrapper.cpp)
target_link_libraries(${PROJECT_NAME} m tinyxml2)

endif(USE_ROS)
