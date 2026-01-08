# Manual Robot Movement Guide

Simple script to move the robot arm to specific joint angles for testing and debugging.

## Quick Start

### Prerequisites

1. **ROS Core running**:
   ```bash
   roscore
   ```

2. **Robot driver running**:
   ```bash
   source ~/catkin_ws/devel/setup.bash
   source /opt/ros/noetic/setup.bash
   roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
   ```
   On pendant: Select "ExternalControl" program and run it

3. **Build the package** (first time only):
   ```bash
   cd ~/catkin_ws
   catkin build chess_ros_bridge
   source devel/setup.bash
   ```

## Usage

### Method 1: Command Line Arguments

Move robot to specific joint angles:

```bash
source ~/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge move_robot_manual.py <elbow> <shoulder_lift> <shoulder_pan> <wrist_1> <wrist_2> <wrist_3> [duration] [--direct]
```

**Example** (from lab terminal):
```bash
rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19
```

**With custom duration** (5 seconds):
```bash
rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19 5.0
```

**Using direct topic publish** (matches manual rostopic pub command exactly):
```bash
rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19 4.0 --direct
```

The `--direct` flag publishes directly to the goal topic, exactly matching the manual `rostopic pub` command. This ensures 100% compatibility with the manual command you tested in the lab.

### Method 2: Interactive Mode

Enter waypoints one by one:

```bash
source ~/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge move_robot_manual.py --interactive
```

**With direct publish mode** (matches manual command):
```bash
rosrun chess_ros_bridge move_robot_manual.py --interactive --direct
```

**Interactive session example**:
```
=== Interactive Robot Movement ===
Enter joint angles (6 values) or 'q' to quit
Format: elbow shoulder_lift shoulder_pan wrist_1 wrist_2 wrist_3
Example: 1.37 1.0 -0.355 -2.08 -1.47 0.19

Current position: [1.37, 1.0, -0.355, -2.08, -1.47, 0.19]
Enter joint angles (or 'q' to quit): 0.0 -1.57 0.0 -1.57 0.0 0.0
Duration in seconds (default 4.0): 3.0
Moving to joints: [0.0, -1.57, 0.0, -1.57, 0.0, 0.0]
Duration: 3.0 seconds
Motion completed successfully!
Movement completed!

Current position: [0.0, -1.57, 0.0, -1.57, 0.0, 0.0]
Enter joint angles (or 'q' to quit): q
Exiting...
```

### Method 3: Get Current Position

View current joint positions:

```bash
rosrun chess_ros_bridge move_robot_manual.py --current
```

**Output**:
```
Current joint positions: [1.37, 1.0, -0.355, -2.08, -1.47, 0.19]

To move to this position:
  rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19
```

## Joint Order

The script uses the **command order** (as required by the robot controller):

```
[elbow_joint, shoulder_lift_joint, shoulder_pan_joint, 
 wrist_1_joint, wrist_2_joint, wrist_3_joint]
```

**Important**: This is different from the internal representation. The script handles the conversion automatically.

## Common Waypoints

### Safe Home Position
```bash
rosrun chess_ros_bridge move_robot_manual.py 0.0 -1.57 0.0 -1.57 0.0 0.0
```

### From Lab Test (Working Example)
```bash
rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19
```

### From Lab Test with Direct Publish (Exact Match)
```bash
rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19 4.0 --direct
```

### Extended Position
```bash
rosrun chess_ros_bridge move_robot_manual.py 1.57 -1.0 0.0 -1.57 -1.57 0.0
```

## Troubleshooting

### Issue: "Failed to connect to trajectory action server"
**Solution**: Make sure the robot driver is running:
```bash
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
```
And the robot is in "ExternalControl" mode on the pendant.

### Issue: "No joint state received"
**Solution**: The robot driver must be publishing joint states. Check:
```bash
rostopic echo -n 1 /joint_states
```

### Issue: Motion times out
**Solution**: 
1. Increase duration: `rosrun chess_ros_bridge move_robot_manual.py <angles> 8.0`
2. Check robot is not in emergency stop
3. Verify joint angles are within limits

### Issue: Robot moves to wrong position
**Solution**: Verify joint order matches:
- `elbow_joint` (first)
- `shoulder_lift_joint` (second)
- `shoulder_pan_joint` (third)
- `wrist_1_joint` (fourth)
- `wrist_2_joint` (fifth)
- `wrist_3_joint` (sixth)

## Comparison with Manual rostopic pub

### Manual Command (from lab):
```bash
rostopic pub -1 /scaled_pos_joint_traj_controller/follow_joint_trajectory/goal \
  control_msgs/FollowJointTrajectoryActionGoal \
  "goal: {trajectory: {joint_names: ['elbow_joint', 'shoulder_lift_joint', 'shoulder_pan_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'], points: [{positions: [1.37, 1.0, -0.355, -2.08, -1.47, 0.19], time_from_start: {secs: 4}}]}}"
```

### Equivalent Script Commands:

**Option 1: Direct publish (100% match, recommended for compatibility)**:
```bash
rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19 4.0 --direct
```
This publishes directly to the same topic with the same message structure as the manual command.

**Option 2: Action client (better feedback, waits for completion)**:
```bash
rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19 4.0
```
This uses the action client API which provides completion feedback.

**Advantages of the script**:
- Much simpler to use than manual command
- Interactive mode for testing multiple waypoints
- Shows current position
- Better error handling
- `--direct` flag ensures 100% compatibility with manual command
- Default mode uses action client for better feedback

## Safety Notes

**Always verify joint angles before moving**
- Check workspace limits
- Start with slow movements (longer duration)
- Use `--current` to see where robot is before moving

**Test in small increments**
- Move to intermediate positions first
- Verify robot is responding correctly
- Keep emergency stop accessible

## Integration with Other Scripts

This script can be used as a building block for:
- Testing IK solutions
- Calibrating board positions
- Verifying robot responsiveness
- Debugging motion issues

## Help

Show usage information:
```bash
rosrun chess_ros_bridge move_robot_manual.py --help
```

Or just run without arguments:
```bash
rosrun chess_ros_bridge move_robot_manual.py
```

