# Vision-Robot Integration Commands

## Complete Setup Sequence

### Step 1: Start ROS Core
```bash
roscore
```

### Step 2: Start Robot Driver
```bash
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
```
On pendant: Select "ExternalControl" program and run it

### Step 3: Start Board Mapping & IK Services
```bash
source ~/catkin_ws/devel/setup.bash
rosrun board_mapping board_mapper.py
```

In another terminal:
```bash
source ~/catkin_ws/devel/setup.bash
rosrun pick_place_core ik_solver_node.py
```

### Step 4: Verify Waypoints
```bash
source ~/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge waypoint_calibrator.py
```

Menu options:
- `1` - List waypoints
- `2` - Test waypoint (enter name like "home")
- `3` - Save current position
- `6` - Test sequence (home → hover → home)

### Step 5: Test Manual Sequence
```bash
source ~/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge vision_robot_integration.py --manual e2 e4
```

### Step 6: Vision-Robot Integration

**Terminal 1 - Vision:**
```bash
python run.py --live
```
Press `s` to capture frame.

**Terminal 2 - Robot Integration:**
```bash
source ~/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge vision_robot_integration.py
```

### Step 7: Web Interface with Auto-Robot

**Terminal 1 - WebSocket Bridge:**
```bash
python start_all.py
```
Or manually:
```bash
python src/websocket/vision_gameplay_bridge.py
```

**Terminal 2 - Vision (optional):**
```bash
python run.py --live
```

**Browser:**
1. Open `src/web_interface/index.html` or `http://localhost:8080`
2. Check "Auto-execute robot on chess moves" checkbox
3. Make a move on the chess board
4. Robot automatically executes full sequence

## Quick Reference

### Waypoint Calibration
```bash
source ~/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge waypoint_calibrator.py
```

### Test Manual Move
```bash
source ~/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge vision_robot_integration.py --manual e2 e4
```

### Check Robot Connection
```bash
rostopic echo /joint_states
```

### Check Waypoints
```bash
cat config/robot_waypoints.json
```

## Files

- Waypoints: `config/robot_waypoints.json`
- Vision data: `gameplay_data/latest_frame_data.json`

## Services Required

- `/square_to_pose` - Board mapping service
- `/ik_solve` - IK solver service
- `/scaled_pos_joint_traj_controller/follow_joint_trajectory` - Robot trajectory controller

