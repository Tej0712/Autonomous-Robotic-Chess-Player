cmake_minimum_required(VERSION 3.0.2)
project(chess_robot_ros)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  geometry_msgs
  chess_robot_msgs
)

catkin_package(
  CATKIN_DEPENDS rospy std_msgs geometry_msgs chess_robot_msgs
)

catkin_install_python(PROGRAMS
  src/chess_robot_ros_wrapper.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

