cmake_minimum_required(VERSION 3.0.2)
project(gripper_server)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  std_srvs
)

catkin_package(
  CATKIN_DEPENDS rospy std_msgs std_srvs
)

catkin_install_python(PROGRAMS
  scripts/gripper_control_server.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

