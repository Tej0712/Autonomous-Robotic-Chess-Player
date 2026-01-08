cmake_minimum_required(VERSION 3.0.2)
project(board_mapping)

find_package(catkin REQUIRED COMPONENTS
  rospy std_msgs geometry_msgs message_generation
)

add_service_files(FILES SquareToPose.srv)
generate_messages(DEPENDENCIES std_msgs geometry_msgs)

catkin_package(CATKIN_DEPENDS message_runtime std_msgs geometry_msgs)

catkin_install_python(PROGRAMS scripts/board_mapper.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
