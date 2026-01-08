# IK Solver Testing Guide

## Path Setup

**Lab Device (Ubuntu):** `catkin_ws` and `sd07` are siblings at `~/coms4020/`  
**Local Device (Mac):** `catkin_ws` is inside `sd07_joseph_hoane_1` folder

## Robot Hardware Setup (Lab Device Only)

### Step 1: Initial Robot Configuration

1. Switch on the robot using the pendant
2. Activate the gripper through its tab on the top-right of the pendant interface
3. Connect the robot to your computer using the provided ethernet cable
4. **Important:** Do not switch the adapters connected to the cable as they have their MAC addresses configured

### Step 2: Network Configuration

The network setup uses a fixed IP configuration:
- **Robot IP:** 192.168.56.100
- **Computer IP:** 192.168.56.1

**Note:** Both devices must be in the same domain to communicate properly. Do not change the system's IP address.

## ROS Environment Setup (Lab Device)

### Step 3: Source ROS Environment

```bash
source ~/coms4020/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
```

**Expected:** No errors  
**Why:** Loads ROS and workspace environment variables

### Step 4: Launch Robot Arm Controller

```bash
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
```

**Expected:** Robot driver starts and connects to robot  
**Why:** Establishes communication with UR10e robot arm

### Step 5: Pendant Configuration

On the robot pendant:
1. Choose the program "ExternalControl"
2. Run the selected program

**Expected:** ExternalControl program runs on pendant  
**Why:** Enables remote control of robot

### Step 6: Launch Gripper Controller

Open another terminal:

```bash
source ~/coms4020/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch robotiq_control ur_cmodel_simple_controller.launch
```

**Expected:** Gripper controller starts  
**Why:** Enables gripper control via ROS

### Step 7: Switch to Remote Mode

Once both controllers and ExternalControl program are running:
1. Switch from "Local" to "Remote" on the top-right of the pendant

**Expected:** Pendant shows "Remote" mode  
**Why:** Robot is now ready for remote control

## Setup and Build

### Step 8: Build Catkin Workspace (After Robot Setup)

**Lab Device:**
```bash
cd ~/coms4020/catkin_ws
catkin build pick_place_core chess_ros_bridge
source devel/setup.bash
```

**Local Device:**
```bash
cd ~/Desktop/Fall_2025/COMS402/sd07_joseph_hoane_1/catkin_ws
catkin build pick_place_core chess_ros_bridge
source devel/setup.bash
```

**Expected:** Build completes without errors  
**Why:** Compiles IK solver node and test scripts

## Start Services

### Step 9: Start ROS Core (if not already running)

**Note:** If robot arm controller is running, ROS core is already active. Skip this step.
```bash
roscore
```

**Expected:** ROS master starts  
**Why:** Required for all ROS services and nodes

### Step 10: Start IK Solver Service

**Lab Device:**
```bash
source ~/coms4020/catkin_ws/devel/setup.bash
rosrun pick_place_core ik_solver_node.py
```

**Local Device:**
```bash
source ~/Desktop/Fall_2025/COMS402/sd07_joseph_hoane_1/catkin_ws/devel/setup.bash
rosrun pick_place_core ik_solver_node.py
```

**Expected:** `IK solver ready (service: /ik_solve)`  
**Why:** Provides `/ik_solve` service for inverse kinematics

### Step 11: Verify Services (Optional)

**Lab Device:**
```bash
source ~/coms4020/catkin_ws/devel/setup.bash
rosservice list | grep ik_solve
```

**Local Device:**
```bash
source ~/Desktop/Fall_2025/COMS402/sd07_joseph_hoane_1/catkin_ws/devel/setup.bash
rosservice list | grep ik_solve
```

**Expected:** `/ik_solve` appears in list  
**Why:** Confirms IK service is running

## Testing

### Test 1: Verify IK Service

**Lab Device:**
```bash
source ~/catkin_ws/devel/setup.bash
rosservice call /ik_solve '{target_pose: {header: {seq: 0, stamp: {secs: 0, nsecs: 0}, frame_id: "base_link"}, pose: {position: {x: 0.5, y: 0.0, z: 0.3}, orientation: {x: 0.707, y: 0.0, z: 0.0, w: 0.707}}}, frame_id: ""}'
```

**Alternative (multi-line format):**
```bash
rosservice call /ik_solve "target_pose:
  header:
    seq: 0
    stamp:
      secs: 0
      nsecs: 0
    frame_id: 'base_link'
  pose:
    position:
      x: 0.5
      y: 0.0
      z: 0.3
    orientation:
      x: 0.707
      y: 0.0
      z: 0.0
      w: 0.707
frame_id: ''"
```

**Local Device:**
```bash
source ~/Desktop/Fall_2025/COMS402/sd07_joseph_hoane_1/catkin_ws/devel/setup.bash
rosservice call /ik_solve '{target_pose: {header: {seq: 0, stamp: {secs: 0, nsecs: 0}, frame_id: "base_link"}, pose: {position: {x: 0.5, y: 0.0, z: 0.3}, orientation: {x: 0.707, y: 0.0, z: 0.0, w: 0.707}}}, frame_id: ""}'
```

**Expected:** 
```
success: True
joint_angles: [values...]
message: "IK solved successfully"
```

**Why:** Tests IK solver can compute joint angles for a target position

### Test 2: Test IK/FK Without Robot Movement

**Lab Device:**
```bash
source ~/coms4020/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge test_ik_fk.py --no-move
```

**Local Device:**
```bash
source ~/Desktop/Fall_2025/COMS402/sd07_joseph_hoane_1/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge test_ik_fk.py --no-move
```

**Expected:** Position error < 1mm, verification passed  
**Why:** Validates IK solution accuracy using forward kinematics

### Test 3: Test IK/FK With Robot Movement

**Lab Device:**
```bash
source ~/coms4020/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge test_ik_fk.py b1 b2
```

**Local Device:**
```bash
source ~/Desktop/Fall_2025/COMS402/sd07_joseph_hoane_1/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge test_ik_fk.py b1 b2
```

**Expected:** Robot moves from b1 to b2 hover position  
**Why:** Tests full IK/FK pipeline with actual robot movement

### Test 4: Test Basic Arm Movements

**Lab Device:**
```bash
source ~/coms4020/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge arm_movement_demo.py --direction demo
```

**Local Device:**
```bash
source ~/Desktop/Fall_2025/COMS402/sd07_joseph_hoane_1/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge arm_movement_demo.py --direction demo
```

**Expected:** Robot moves up, left, right, then down  
**Why:** Tests IK with simple cartesian movements

## Complete Test Sequence (Lab Device)

**Terminal 1 - Robot Arm Controller:**
```bash
source ~/coms4020/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
```
Then on pendant: Select "ExternalControl" and run it

**Terminal 2 - Gripper Controller:**
```bash
source ~/coms4020/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch robotiq_control ur_cmodel_simple_controller.launch
```
Then on pendant: Switch to "Remote" mode

**Terminal 3 - IK Solver:**

**Lab Device:**
```bash
source ~/coms4020/catkin_ws/devel/setup.bash
rosrun pick_place_core ik_solver_node.py
```

**Local Device:**
```bash
cd ~/Desktop/Fall_2025/COMS402/sd07_joseph_hoane_1
source catkin_ws/devel/setup.bash
rosrun pick_place_core ik_solver_node.py
```

**Terminal 4 - Vision (if needed):**
```bash
cd ~/coms4020/sd07
python run.py --live
```

**Terminal 5 - Run Tests:**

**Lab Device:**
```bash
source ~/coms4020/catkin_ws/devel/setup.bash

# Test without movement
rosrun chess_ros_bridge test_ik_fk.py --no-move

# Test with movement (requires robot)
rosrun chess_ros_bridge test_ik_fk.py a1 a2
```

## Complete Test Sequence (Local Device)

**Terminal 1 - ROS Core:**
```bash
roscore
```

**Terminal 2 - IK Solver:**
```bash
cd ~/Desktop/Fall_2025/COMS402/sd07_joseph_hoane_1
source catkin_ws/devel/setup.bash
rosrun pick_place_core ik_solver_node.py
```

**Terminal 3 - Vision (if needed):**
```bash
cd ~/Desktop/Fall_2025/COMS402/sd07_joseph_hoane_1
python run.py --live
```

**Terminal 4 - Run Tests:**
```bash
cd ~/Desktop/Fall_2025/COMS402/sd07_joseph_hoane_1
source catkin_ws/devel/setup.bash

# Test without movement
rosrun chess_ros_bridge test_ik_fk.py --no-move

# Test with movement (requires robot)
rosrun chess_ros_bridge test_ik_fk.py a1 a2
```

## Notes

- IK solver solves for 3 joints (shoulder_pan, shoulder_lift, elbow)
- Wrist joints are automatically set to keep gripper pointing down
- IK solutions may have different wrist angles than saved waypoints, but positions match within 1mm
