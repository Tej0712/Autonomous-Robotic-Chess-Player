cmake_minimum_required(VERSION 3.0.2)
project(pick_place_core)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  geometry_msgs
  message_generation
  board_mapping
)

add_service_files(
  FILES
  MovePiece.srv
  IKSolve.srv
)

generate_messages(
  DEPENDENCIES std_msgs geometry_msgs
)

catkin_package(
  CATKIN_DEPENDS rospy std_msgs geometry_msgs message_runtime board_mapping
)

catkin_install_python(PROGRAMS
  scripts/executor.py
  scripts/executor_with_ik.py
  scripts/ik_solver_node.py
  scripts/simple_executor.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
