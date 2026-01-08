# Chess Square Waypoints - Quick Commands

## Complete Startup (From Scratch)

### Terminal 1: ROS Core
```bash
roscore
```

### Terminal 2: Robot Driver
```bash
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
```
**On pendant**: Select "ExternalControl" program and run it

### Terminal 3: Test Commands
```bash
source ~/catkin_ws/devel/setup.bash
```

## Test a2 and a3 Waypoints

### Test a2 Square
```bash
# Move to a2 hover position
rosrun chess_ros_bridge chess_move_executor.py a2 hover

# Move to a2 drop position
rosrun chess_ros_bridge chess_move_executor.py a2 drop
```

### Test a3 Square
```bash
# Move to a3 hover position
rosrun chess_ros_bridge chess_move_executor.py a3 hover

# Move to a3 drop position
rosrun chess_ros_bridge chess_move_executor.py a3 drop
```

### Test Move from a2 to a3
```bash
# Execute complete move: a2 -> a3
rosrun chess_ros_bridge chess_move_executor.py a2 a3
```

## Waypoint Calibrator

```bash
rosrun chess_ros_bridge waypoint_calibrator.py
```

Menu options:
- **8**: List chess square waypoints
- **9**: Save current position as chess square waypoint
- **10**: Test chess square waypoint

## Execute Chess Moves

```bash
# Execute move from e2 to e4
rosrun chess_ros_bridge chess_move_executor.py e2 e4

# Move to square (hover)
rosrun chess_ros_bridge chess_move_executor.py e4 hover

# Move to square (drop)
rosrun chess_ros_bridge chess_move_executor.py e4 drop

# Execute move with custom duration
rosrun chess_ros_bridge chess_move_executor.py e2 e4 5.0
```
