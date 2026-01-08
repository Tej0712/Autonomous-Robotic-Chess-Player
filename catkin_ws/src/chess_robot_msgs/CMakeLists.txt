cmake_minimum_required(VERSION 3.0.2)
project(chess_robot_msgs)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  geometry_msgs
  sensor_msgs
  message_generation
)

add_message_files(
  FILES
  BoardCorners.msg
  ChessBoard.msg
  ChessMove.msg
  ChessPiece.msg
  GameState.msg
  PiecePosition.msg
  VisionDetection.msg
)

add_service_files(
  FILES
  DetectBoard.srv
  DetectPieces.srv
  GetGameState.srv
  MakeMove.srv
  ResetGame.srv
)

generate_messages(
  DEPENDENCIES
  std_msgs
  geometry_msgs
  sensor_msgs
)

catkin_package(
  CATKIN_DEPENDS rospy std_msgs geometry_msgs sensor_msgs message_runtime
)

