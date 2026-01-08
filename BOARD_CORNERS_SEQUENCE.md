# Board Corners Sequence Script

Script to move the robot through a predefined sequence of board corner positions.

## Sequence

The script executes the following sequence:

1. Home - Starting position
2. Board Hover - Hovering above board center
3. Bottom Left Corner - Bottom left corner of board
4. Board Hover - Return to hover position
5. Bottom Right Corner - Bottom right corner of board
6. Board Hover - Return to hover position
7. Top Left Corner - Top left corner of board
8. Board Hover - Return to hover position
9. Top Right Corner - Top right corner of board
10. Board Hover - Return to hover position
11. Home - Return to home position

## Usage

### Basic Usage
```bash
source ~/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge board_corners_sequence.py
```

### With Direct Publish (Matches Manual Command)
```bash
source ~/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge board_corners_sequence.py --direct
```

### With Gripper Control
```bash
source ~/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge board_corners_sequence.py --direct --gripper
```

### With Custom Duration and Gripper Delay
```bash
rosrun chess_ros_bridge board_corners_sequence.py --direct --gripper 5.0 2.0
# 5.0 = duration per waypoint (seconds)
# 2.0 = gripper delay after open/close (seconds)
```

## Prerequisites

1. ROS Core running:
   ```bash
   roscore
   ```

2. Robot driver running:
   ```bash
   source ~/catkin_ws/devel/setup.bash
   source /opt/ros/noetic/setup.bash
   roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
   ```
   On pendant: Select "ExternalControl" program and run it

3. Build the package (first time only):
   ```bash
   cd ~/catkin_ws
   catkin build chess_ros_bridge
   source devel/setup.bash
   ```

## Waypoints

The script uses pre-recorded joint positions:

- Home: `[1.8687, -1.5514, -0.4502, -1.8840, -1.5315, 0.2121]`
- Board Hover: `[1.5103, -0.9686, -0.3574, -2.1323, -1.5508, 0.3043]`
- Bottom Left: `[0.6244, -0.3889, -0.2473, -1.8047, -1.5696, 0.4490]`
- Bottom Right: `[1.6037, -0.8897, -0.0783, -2.2464, -1.5761, 0.5973]`
- Top Left: `[1.1454, -0.6491, -0.5626, -2.0246, -1.5793, 0.0514]`
- Top Right: `[2.0531, -1.1152, -0.5184, -2.4863, -1.4874, 0.0678]`

## Manual Robot Movement

### Move Robot to Specific Joint Angles
```bash
source ~/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge move_robot_manual.py <elbow> <shoulder_lift> <shoulder_pan> <wrist_1> <wrist_2> <wrist_3> [duration] [--direct]
```

Example:
```bash
rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19
```

With direct publish (matches manual rostopic pub command):
```bash
rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19 4.0 --direct
```

### Interactive Mode
```bash
rosrun chess_ros_bridge move_robot_manual.py --interactive
```

### Get Current Position
```bash
rosrun chess_ros_bridge move_robot_manual.py --current
```

### Manual rostopic pub Command (for reference)
```bash
rostopic pub -1 /scaled_pos_joint_traj_controller/follow_joint_trajectory/goal \
  control_msgs/FollowJointTrajectoryActionGoal \
  "goal: {trajectory: {joint_names: ['elbow_joint', 'shoulder_lift_joint', 'shoulder_pan_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'], points: [{positions: [1.37, 1.0, -0.355, -2.08, -1.47, 0.19], time_from_start: {secs: 4}}]}}"
```

## Gripper Control

### Start Gripper Services

Terminal 1: Gripper driver
```bash
roslaunch robotiq_control ur_cmodel_simple_controller.launch
```

Terminal 2: Gripper control server
```bash
rosrun gripper_server gripper_control_server.py
```

### Test Gripper Services
```bash
# Check services are available
rosservice list | grep gripper

# Test opening
rosservice call /gripper/open

# Test closing
rosservice call /gripper/close
```

### Monitor Gripper Command Topic
```bash
rostopic echo /command
```

### Test Direct Topic Publishing
```bash
# Check message type
rostopic type /command
rosmsg show robotiq_msgs/CModelCommand

# Test opening (rPR = 0)
rostopic pub -1 /command robotiq_msgs/CModelCommand "rACT: 1
rGTO: 1
rSP: 255
rFR: 150
rPR: 0"

# Test closing (rPR = 255)
rostopic pub -1 /command robotiq_msgs/CModelCommand "rACT: 1
rGTO: 1
rSP: 255
rFR: 150
rPR: 255"
```

### Gripper Reset Sequence
```bash
# Reset gripper (deactivate then reactivate)
rostopic pub -1 /command robotiq_msgs/CModelCommand "rACT: 0
rGTO: 0
rSP: 255
rFR: 150
rPR: 0"

sleep 2

# Reactivate gripper
rostopic pub -1 /command robotiq_msgs/CModelCommand "rACT: 1
rGTO: 1
rSP: 255
rFR: 150
rPR: 0"

sleep 2

# Now try to close
rosservice call /gripper/close
```

### Customize Gripper Actions in Sequence

Edit `board_corners_sequence.py` and modify the `gripper_actions` dictionary:
```python
self.gripper_actions = {
    'bottom_left': 'close',   # Close gripper at bottom_left
    'top_right': 'open',      # Open gripper at top_right
    # Add more waypoints as needed
}
```

## Robot Status Checks

### Check Robot Program Status
```bash
rostopic echo /ur_hardware_interface/robot_program_running -n 1
rostopic echo /ur_hardware_interface/robot_mode -n 1
rostopic echo /ur_hardware_interface/safety_mode -n 1
```

### Check URScript Execution
```bash
# Send test URScript command
rostopic pub -1 /ur_hardware_interface/script_command std_msgs/String "data: 'textmsg(\"Hello from ROS\")'"

# Monitor script command topic
rostopic echo /ur_hardware_interface/script_command
```

Check robot pendant for message display to verify URScript execution.

### Check Joint States
```bash
rostopic echo -n 1 /joint_states
```

## Troubleshooting

### Issue: Services not found
Solution: Start gripper server:
```bash
rosrun gripper_server gripper_control_server.py
```

### Issue: Failed to connect to trajectory action server
Solution: Make sure the robot driver is running:
```bash
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
```
And the robot is in "ExternalControl" mode on the pendant.

### Issue: No joint state received
Solution: The robot driver must be publishing joint states. Check:
```bash
rostopic echo -n 1 /joint_states
```

### Issue: Motion times out
Solution:
1. Increase duration: `rosrun chess_ros_bridge move_robot_manual.py <angles> 8.0`
2. Check robot is not in emergency stop
3. Verify joint angles are within limits

### Issue: Gripper services return success but gripper doesn't move
Diagnostic steps:
1. Check if command topic receives messages: `rostopic echo /command`
2. Check if URScript is published: `rostopic echo /ur_hardware_interface/script_command`
3. Verify robot executes URScript (check robot pendant for textmsg output)
4. Check Robotiq URCap installation on robot
5. Verify gripper hardware connection
6. Check robot program status: `rostopic echo /ur_hardware_interface/robot_program_running -n 1`

### Issue: Robot moves to wrong position
Solution: Verify joint order matches:
- elbow_joint (first)
- shoulder_lift_joint (second)
- shoulder_pan_joint (third)
- wrist_1_joint (fourth)
- wrist_2_joint (fifth)
- wrist_3_joint (sixth)

## Stockfish Installation (Linux)

### Quick Install
```bash
sudo apt-get update
sudo apt-get install stockfish
```

### Verify Installation
```bash
stockfish --help
```

### Manual Installation
If you have a Linux Stockfish binary, place it as `bin/stockfish_linux`:
```bash
# Extract and copy binary
unzip stockfish_16_linux_x64_avx2.zip
cp stockfish_16_linux_x64_avx2/stockfish bin/stockfish_linux
chmod +x bin/stockfish_linux

# Test it
bin/stockfish_linux --help
```

The code automatically detects and uses the correct binary for each platform.

## Complete Test Sequence

### Full System Startup (4 Terminals)

Terminal 1: ROS Core
```bash
roscore
```

Terminal 2: Robot Driver
```bash
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
```
On pendant: Select "ExternalControl" program and run it

Terminal 3: Gripper Driver
```bash
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch robotiq_control ur_cmodel_simple_controller.launch
```
On pendant: Switch to "Remote" mode

Terminal 4: Gripper Control Server
```bash
source ~/catkin_ws/devel/setup.bash
rosrun gripper_server gripper_control_server.py
```

### Verify Services
```bash
rosservice list | grep -E "move_piece|square_to_pose|gripper"
```

Should see:
- `/gripper/close`
- `/gripper/open`
- `/move_piece`
- `/square_to_pose`

### Run Sequence
```bash
source ~/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge board_corners_sequence.py --direct --gripper
```
