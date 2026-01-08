cmake_minimum_required(VERSION 3.0.2)
project(chess_ros_bridge)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  geometry_msgs
  chess_robot_msgs
  pick_place_core
  board_mapping
)

catkin_package(
  CATKIN_DEPENDS rospy std_msgs geometry_msgs chess_robot_msgs pick_place_core board_mapping
)

catkin_install_python(PROGRAMS
  scripts/chess_ros_bridge.py
  scripts/move_executor.py
  scripts/pick_place_demo.py
  scripts/move_robot_manual.py
  scripts/board_corners_sequence.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)


