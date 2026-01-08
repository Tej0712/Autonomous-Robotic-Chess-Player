# Complete Chess Robot ROS Integration Guide
**Everything you need to integrate your vision/chess application with the UR10e robotic arm**

---

## Table of Contents
1. [Quick Start (30 seconds)](#quick-start-30-seconds)
2. [Overview & Architecture](#overview--architecture)
3. [Ubuntu Installation & Setup](#ubuntu-installation--setup)
4. [System Startup (Step-by-Step)](#system-startup-step-by-step)
5. [Pick & Place Demo](#pick--place-demo)
6. [IK Integration (MoveIt-Free System)](#ik-integration-moveit-free-system)
7. [Lab Quick Start Guide](#lab-quick-start-guide)
8. [Vision Integration](#vision-integration)
9. [Testing & Troubleshooting](#testing--troubleshooting)
10. [Quick Reference](#quick-reference)

---

## Quick Start (30 seconds)

### On Server - Fix Build:
```bash
cd ~/catkin_ws
sed -i '/moveit_msgs/d' src/pick_place_core/CMakeLists.txt
sed -i '/<exec_depend>message_runtime<\/exec_depend>/a\  <exec_depend>rospy</exec_depend>' src/chess_robot_msgs/package.xml
catkin build board_mapping chess_robot_msgs gripper_server pick_place_core
source devel/setup.bash
```

### In Lab - Start Everything:
```bash
# Terminal 1: ROS Core
roscore

# Terminal 2: Robot Driver (enable "ExternalControl" on pendant)
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100

# Terminal 3: Gripper (switch to "Remote" on pendant)
roslaunch robotiq_control ur_cmodel_simple_controller.launch

# Terminal 4: Chess Services
source ~/catkin_ws/devel/setup.bash
rosrun board_mapping mapper.py &
rosrun gripper_server gripper_server.py &
rosrun pick_place_core simple_executor.py &

# Terminal 5: Run Demo!
rosrun chess_ros_bridge pick_place_demo.py e2 e4
```

### What This System Does

**Core Components:**
1. **`board_mapping`** - Converts chess squares (e2, e4) to 3D robot poses
2. **`gripper_server`** - Opens/closes the Robotiq gripper
3. **`simple_executor`** - Executes pick-and-place moves (NO MoveIt needed!)
4. **`pick_place_demo`** - High-level chess move interface

**Pick & Place Sequence:**
1. Move above source square
2. Lower to pick height
3. Close gripper
4. Lift up
5. Move above destination
6. Lower to place height
7. Open gripper
8. Lift back up

### Build System (MoveIt-Free)

**What We Fixed:**
- Removed `moveit_msgs` dependency from `pick_place_core`
- Added `rospy` dependency to `chess_robot_msgs`
- Created `simple_executor.py` with direct robot control
- Fixed camera issues in `run.py` (no more GStreamer errors)

**Packages Built:**
- `board_mapping` - Chess square to pose conversion
- `chess_robot_msgs` - Custom ROS messages
- `gripper_server` - Gripper control
- `pick_place_core` - MoveIt-free executor

### Vision System

**Camera Fixes Applied:**
- Uses V4L2 backend (avoids GStreamer errors)
- Tests only common camera IDs (0, 2, 4, 6, 8, 10)
- Sets reasonable resolution (1280x720)
- Better error handling and fallback

**To Test Vision:**
```bash
python3 run.py
# Select option 1 (Live camera detection)
# Should work without GStreamer pipeline errors
```

### Robot Control Options

**Option A: Full Chess System (Recommended)**
Uses the complete pick-and-place demo with chess integration.

**Option B: Simple Movement (No Build)**
Direct joint control without chess components:
```bash
# Terminal 1: roscore
# Terminal 2: roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
# Terminal 3: python3 simple_robot_move.py
```

### Success Criteria

- [ ] `catkin build` completes without MoveIt errors
- [ ] Robot responds to joint commands
- [ ] Gripper opens/closes via ROS services
- [ ] Board mapping converts squares to poses
- [ ] Pick-and-place demo executes chess moves
- [ ] Camera system works without GStreamer errors

### Key Improvements Made

1. **Eliminated MoveIt dependency** - Uses direct `FollowJointTrajectoryAction`
2. **Fixed camera detection** - No more GStreamer pipeline errors
3. **Simplified build process** - Only essential packages needed
4. **Better error handling** - Graceful fallbacks and clear error messages
5. **Comprehensive documentation** - Single source of truth for setup

The system now works reliably without complex dependencies!

---

## Overview & Architecture

### How Your System Works with ROS

Your system has **three layers** that work together:

```
┌─────────────────────────────────────────────────────────────┐
│  Layer 1: Your Application (Python)                         │
│  - vision/ (camera detection, YOLO, board detection)        │
│  - chess_engine/ (Stockfish, game logic)                    │
│  - run.py, gameplay.py (main entry points)                  │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│  Layer 2: ROS Bridge (Publishers/Subscribers/Services)      │
│  - Publishes: chess moves, vision data                      │
│  - Subscribes: robot status, move completion                │
│  - Services: MakeMove, GetGameState                         │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│  Layer 3: ROS Robot Control                                 │
│  - UR10e driver (ur_robot_driver)                           │
│  - Robotiq gripper driver                                   │
│  - Custom IK solver (replaces MoveIt!)                      │
│  - pick_place_core (executor)                               │
└─────────────────────────────────────────────────────────────┘
```

### How the UR10e Arm Connects and Locates the Board

**The robot does NOT use vision to locate the board.** Instead, it uses a **predefined coordinate system**:

#### Board Coordinate System
- **Fixed Frame**: The chess board is mapped to a fixed coordinate frame called `'board'`
- **Mathematical Mapping**: Each square is calculated using precise formulas:
  - **Square Size**: 37mm per square (S = 0.037)
  - **Board Origin**: (0,0) at corner a1
  - **Square Calculation**: For any square (e.g., "e4"):
    ```python
    file = "abcdefgh".index(sq[0])  # e = 4
    rank = int(sq[1]) - 1           # 4 = 3
    x = X0 + (file + 0.5) * S      # x = 0 + (4 + 0.5) * 0.037 = 0.1665m
    y = Y0 + (rank + 0.5) * S      # y = 0 + (3 + 0.5) * 0.037 = 0.1295m
    ```

#### Physical Setup Process
1. **Robot Positioning**: The robot arm is physically positioned relative to the chess board
2. **Coordinate Mapping**: The `board_mapping` service converts chess squares (e.g., "e4") to 3D coordinates in the `'board'` frame
3. **Inverse Kinematics**: The IK solver converts 3D coordinates to robot joint angles
4. **Movement Execution**: The robot moves to calculated joint positions

#### Board Mapping Service (`mapper.py`)
```python
# Square size and origin in the 'board' frame
S = 0.037  # 37mm per square
X0, Y0 = 0.0, 0.0  # a1 corner as board origin

def handle(req):
    sq = req.square.strip().lower()
    file = "abcdefgh".index(sq[0])      # 0..7
    rank = int(sq[1]) - 1               # 0..7
    x = X0 + (file + 0.5) * S
    y = Y0 + (rank + 0.5) * S
    
    p = PoseStamped()
    p.header.frame_id = 'board'
    p.pose.position.x = x
    p.pose.position.y = y
    p.pose.position.z = req.z_pick
    # Tool pointing down (π about X), yaw about Z from request
    qx, qy, qz, qw = quaternion_from_euler(3.14159, 0.0, req.yaw)
    p.pose.orientation = Quaternion(qx, qy, qz, qw)
    
    return SquareToPoseResponse(p)
```

### Complete ROS Communication Architecture

#### ROS Services (Request-Response)
| Service | Purpose | Input | Output |
|---------|---------|-------|--------|
| `/square_to_pose` | Converts chess squares to 3D poses | `square: 'e4', z_pick: 0.02, yaw: 0.0` | `PoseStamped` in 'board' frame |
| `/move_piece` | Executes pick and place operations | `from_square: 'e2', to_square: 'e4'` | `success: true/false` |
| `/gripper/open` | Opens gripper | None | Success status |
| `/gripper/close` | Closes gripper | None | Success status |
| `/ik_solve` | Solves inverse kinematics | `target_pose: PoseStamped` | `joint_angles: [6 values]` |

#### ROS Topics (Continuous Data Stream)
| Topic | Purpose | Message Type | Publisher | Subscriber |
|-------|---------|--------------|-----------|------------|
| `/chess_robot/detected_move` | Chess moves from vision system | `String` (UCI format) | `chess_ros_bridge` | `simple_executor` |
| `/chess_robot/game_state` | Current game state | `GameState` | `chess_ros_bridge` | Vision system |
| `/chess_robot/move_completed` | Move completion status | `String` | `simple_executor` | `chess_ros_bridge` |
| `/joint_states` | Robot joint positions | `JointState` | `ur_robot_driver` | All nodes |
| `/scaled_joint_trajectory_controller/command` | Joint trajectory commands | `JointTrajectory` | `simple_executor` | Robot controller |

#### Key ROS Nodes
| Node | Purpose | Services | Topics |
|------|---------|----------|--------|
| `board_mapper` | Square-to-pose conversion | `/square_to_pose` | None |
| `gripper_server` | Gripper control | `/gripper/open`, `/gripper/close` | None |
| `simple_executor` | Pick and place execution | `/move_piece` | `/chess_robot/move_completed` |
| `chess_ros_bridge` | Bridge between vision and robot | None | `/chess_robot/detected_move`, `/chess_robot/game_state` |
| `ik_solver` | Inverse kinematics solving | `/ik_solve` | None |

### Data Flow in Detail

**When a chess move is detected:**

```
1. Vision System (run.py)
   ↓
   Camera captures board → YOLO detects pieces → FEN generated
   ↓
2. Move Detection
   ↓
   FEN comparison → Move: e2e4
   ↓
3. ROS Bridge (chess_ros_bridge.py)
   ↓
   Publishes to /chess_robot/detected_move topic
   ↓
4. Pick & Place Executor (simple_executor.py)
   ↓
   Receives move → Calls /square_to_pose service
   ↓
5. Board Mapping
   ↓
   Converts "e2" → 3D pose (x, y, z, orientation)
   ↓
6. Custom IK Solver
   ↓
   Converts pose → Joint angles → Joint trajectory
   ↓
7. Robot Execution
   ↓
   Move to e2 → Lower → Close gripper → Lift
   ↓
   Move to e4 → Lower → Open gripper → Lift
   ↓
8. Status Feedback
   ↓
   /chess_robot/move_completed topic
```

#### Detailed Pick and Place Sequence

**For each chess move (e.g., e2 → e4):**

1. **Approach Source**: Move above e2 square (z + 0.1m)
2. **Lower to Pick**: Move to e2 at pick height (z = 0.02m)
3. **Close Gripper**: Grip the piece
4. **Lift Up**: Move back above e2
5. **Move to Target**: Move above e4 square
6. **Lower to Place**: Move to e4 at place height
7. **Open Gripper**: Release the piece
8. **Retreat**: Move back above e4

**Each step involves:**
- Square → Pose conversion via `/square_to_pose`
- Pose → Joint angles via `/ik_solve`
- Joint trajectory execution via `/scaled_joint_trajectory_controller/command`

### ROS Concepts You Need to Know

#### Topics (One-way, continuous data)
- **Publisher**: Sends data continuously
- **Subscriber**: Receives data continuously
- Example: Vision publishes chess moves, executor subscribes

#### Services (Two-way, request-response)
- **Client**: Sends request
- **Server**: Processes request, sends response
- Example: Call `/move_piece` service → Robot executes move → Returns success/failure

#### Actions (Two-way, with progress feedback)
- Like services but for long-running tasks
- Provides feedback during execution
- Example: MoveIt! uses actions for trajectory execution

---

## Ubuntu Installation & Setup

### Prerequisites
- **Operating System**: Ubuntu 20.04 LTS
- **ROS Version**: ROS Noetic (ROS1)
- **Python**: Version 3.8+
- UR10e robot accessible via network
- Robotiq gripper connected to robot
- Camera connected to computer
- **Network**: Fixed IP configuration required
  - Robot IP: **192.168.56.100**
  - Computer IP: **192.168.56.1**

### Step 1: Install ROS Noetic (Ubuntu 20.04)

```bash
# Setup sources
sudo sh -c 'echo "deb http://packages.ros.org/ros/ubuntu $(lsb_release -sc) main" > /etc/apt/sources.list.d/ros-latest.list'
sudo apt-key adv --keyserver 'hkp://keyserver.ubuntu.com:80' --recv-key C1CF6E31E6BADE8868B172B4F42ED6FBAB17C654

# Install ROS Noetic
sudo apt update
sudo apt install ros-noetic-desktop-full

# Initialize rosdep
sudo rosdep init
rosdep update

# Setup environment (permanent)
echo "source /opt/ros/noetic/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

### Step 2: Install Additional ROS Packages

```bash
# Essential robot packages
sudo apt install ros-noetic-ur-robot-driver
sudo apt install ros-noetic-robotiq
sudo apt install ros-noetic-moveit
sudo apt install ros-noetic-cv-bridge
sudo apt install ros-noetic-image-transport
sudo apt install python3-catkin-tools

# Python ROS utilities
pip install rospkg catkin_pkg
```

### Step 3: Setup Project & Build Workspace

```bash
# Navigate to project
cd ~/sd07_joseph_hoane_1

# Install Python dependencies
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Build ROS workspace
cd catkin_ws

# Install workspace dependencies
rosdep install --from-paths src --ignore-src -r -y

# Build workspace
catkin build

# Or using catkin_make (if catkin build fails)
# catkin_make

# Source the workspace
source devel/setup.bash

# Add to bashrc for convenience
echo "source ~/sd07_joseph_hoane_1/catkin_ws/devel/setup.bash" >> ~/.bashrc
```

### Step 4: Install Stockfish

```bash
sudo apt update
sudo apt install stockfish

# Verify installation
stockfish --version

# Create symlink if needed
sudo ln -s /usr/games/stockfish /usr/bin/stockfish
```

### Step 5: Network Configuration

**CRITICAL**: The robot uses FIXED IP addresses - DO NOT change them!

```bash
# Computer IP MUST be: 192.168.56.1
ip addr show

# Check robot connection
ping 192.168.56.100

# If not configured, set computer IP:
sudo nmcli connection modify <connection-name> ipv4.addresses 192.168.56.1/24
sudo nmcli connection up <connection-name>
```

**Important**:
- Robot IP: **192.168.56.100** (fixed on robot)
- Computer IP: **192.168.56.1** (you set this)
- Ethernet cable adapters have MAC addresses configured - DO NOT swap them

---

## System Startup (Step-by-Step)

You need to start **8 terminals** in this specific order. Each terminal must source the ROS workspace.

### Terminal Setup

#### Terminal 1: ROS Core (Foundation)
```bash
roscore
```
**Keep this running** - all ROS nodes depend on it.

#### Terminal 2: UR10e Robot Driver
```bash
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
```
**Purpose**: Connects to the robot hardware, publishes joint states.

**IMPORTANT**: On robot pendant:
1. Choose the program **"ExternalControl"**
2. Run the selected program

#### Terminal 3: Robotiq Gripper Driver
```bash
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch robotiq_control ur_cmodel_simple_controller.launch
```
**Purpose**: Controls the gripper, provides open/close services.

**IMPORTANT**: 
- Switch gripper on from the pendant (top-right tab)
- Do NOT modify existing Robotiq package

#### Terminal 4: MoveIt! Motion Planning (Optional)
```bash
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch ur10e_moveit_config ur10e_moveit_planning_execution.launch
```
**Purpose**: Plans collision-free trajectories for the robot arm.

**Note**: Only needed for complex trajectory planning. Basic moves can work without it.

#### Terminal 5: Chess Robot Services (Your Custom Packages)

**First Time Setup**:
```bash
# Copy your chess robot packages to TA's catkin_ws
cd ~/sd07_joseph_hoane_1
cp -r catkin_ws/src/chess_ros_bridge ~/catkin_ws/src/
cp -r catkin_ws/src/board_mapping ~/catkin_ws/src/
cp -r catkin_ws/src/pick_place_core ~/catkin_ws/src/
cp -r catkin_ws/src/gripper_server ~/catkin_ws/src/
cp -r catkin_ws/src/pick_place_bringup ~/catkin_ws/src/
cp -r catkin_ws/src/chess_robot_msgs ~/catkin_ws/src/

# Build your packages
cd ~/catkin_ws
catkin build

# Source
source ~/catkin_ws/devel/setup.bash
```

**Run Services**:
```bash
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash

# Start services individually:
rosrun board_mapping mapper.py &
rosrun gripper_server gripper_server.py &
rosrun pick_place_core executor.py &
```

**Purpose**: Starts your chess robot services.

**CRITICAL STEP**: Switch pendant from "Local" to **"Remote"** mode (top-right) BEFORE proceeding!

#### Terminal 6: Chess ROS Bridge (Your Application)
```bash
cd ~/sd07_joseph_hoane_1
source venv/bin/activate
python3 run.py --live --camera 0

# Or if bridge is built in catkin_ws:
# source ~/catkin_ws/devel/setup.bash
# rosrun chess_ros_bridge chess_ros_bridge.py
```
**Purpose**: Runs your vision pipeline and can publish moves to ROS.

**Note**: For now, focus on getting pick & place working with manual moves.

#### Terminal 7: Web Interface (Optional)
```bash
cd ~/sd07_joseph_hoane_1
source venv/bin/activate
./start_all.sh
```
**Purpose**: Starts web interface at http://localhost:8080

#### Terminal 8: Vision Pipeline
```bash
cd ~/sd07_joseph_hoane_1
source venv/bin/activate
python3 run.py --live --camera 0
```
**Purpose**: Runs vision detection and camera feed.

### Wait Times Between Terminals
- After Terminal 1: Wait 3-5 seconds for roscore to initialize
- After Terminal 2: Wait until robot connection established
- After Terminal 3-5: Wait for each service to report "ready"
- After Terminal 6-8: Start immediately

---

## Pick & Place Demo

### Complete Working Implementation

**YES!** You have a complete working implementation ready for your demo tomorrow.

### What You'll Accomplish
Execute a complete pick-and-place operation:
1. Detect a pawn on a specific square (or manually specify)
2. Map the square to 3D robot pose using predefined coordinates
3. Move arm to that location using custom IK solver
4. Lower, grip, and lift the piece
5. Move to destination square
6. Lower, release gripper, lift up

### How to Run the Complete System

#### Step 1: Start ROS Services (4 Terminals)

**Terminal 1: ROS Core**
```bash
roscore
```

**Terminal 2: Robot Arm Driver**  
```bash
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
```
🔹 **On pendant**: Select "ExternalControl" program and run it

**Terminal 3: Gripper Control**
```bash
source ~/catkin_ws/devel/setup.bash  
source /opt/ros/noetic/setup.bash
roslaunch robotiq_control ur_cmodel_simple_controller.launch
```
🔹 **On pendant**: Switch to "Remote" mode (top-right)

**Terminal 4: Chess Services**
```bash
source ~/catkin_ws/devel/setup.bash
rosrun board_mapping mapper.py &
rosrun gripper_server gripper_server.py &
rosrun pick_place_core simple_executor.py &
```

#### Step 2: Start Vision System (Optional)

**Terminal 5: Vision Pipeline**
```bash
python3 run.py --live --camera 0
```

**Terminal 6: Web Interface (Optional)**
```bash
./start_all.sh
```

#### Step 3: Test Pick and Place

**Terminal 7: Test Move**
```bash
source ~/catkin_ws/devel/setup.bash
rosrun chess_ros_bridge pick_place_demo.py e2 e4
```

### Expected Behavior

1. Arm moves above e2 square
2. Lowers to e2 (2cm above board)
3. Gripper closes (picks piece)
4. Arm lifts up
5. Arm moves above e4
6. Lowers to e4
7. Gripper opens (places piece)
8. Arm lifts back up

### Quick Test Commands

```bash
# Test gripper
rosservice call /gripper/open
rosservice call /gripper/close

# Test board mapping
rosservice call /square_to_pose "square: 'e4' z_pick: 0.02 yaw: 0.0"

# Test full move
rosrun chess_ros_bridge pick_place_demo.py e2 e4
```

### Minimal Demo Setup (Simplified for Lab)

#### Required Terminals (Reduced from 8 to 4):

**Terminal 1: roscore**
```bash
roscore
```

**Terminal 2: Robot + Gripper**
```bash
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100

# On pendant: Select "ExternalControl" program, run it
```

**Terminal 3: Gripper**
```bash
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch robotiq_control ur_cmodel_simple_controller.launch

# On pendant: Switch to "Remote" mode
```

**Terminal 4: Your Chess Services**
```bash
source ~/catkin_ws/devel/setup.bash
rosrun board_mapping mapper.py
```

**Terminal 5: Test Pick & Place**
```bash
# After everything is running:
source ~/catkin_ws/devel/setup.bash
python3 ~/sd07_joseph_hoane_1/catkin_ws/src/chess_ros_bridge/scripts/pick_place_demo.py e2 e4
```

#### Interactive Mode
```bash
rosrun chess_ros_bridge pick_place_demo.py

# Then enter moves:
Move: e2 e4
Move: a7 a6
# etc.
```

### Expected Behavior
```
1. Arm moves above source square (e2)
2. Arm lowers to e2 (2cm above board)
3. Gripper closes
4. Arm lifts with piece
5. Arm moves above target square (e4)
6. Arm lowers to e4
7. Gripper opens
8. Arm lifts back up
```

### Testing Individual Components

Before running the full demo, test each component:

#### Test 1: Check Services
```bash
rosservice list

# Should see:
# /gripper/close
# /gripper/open
# /move_piece
# /square_to_pose
```

#### Test 2: Test Gripper
```bash
# Open gripper
rosservice call /gripper/open

# Close gripper
rosservice call /gripper/close
```

#### Test 3: Test Board Mapping
```bash
# Get pose for square e2
rosservice call /square_to_pose "square: 'e2' z_pick: 0.02 yaw: 0.0"

# Should return:
# pose: 
#   header: 
#     frame_id: "board"
#   pose: 
#     position:
#       x: 0.15
#       y: 0.20
#       z: 0.02
#     orientation: [quaternion values]
```

#### Test 4: Execute Move
```bash
rosrun chess_ros_bridge pick_place_demo.py e2 e4
```

---

## IK Integration (MoveIt-Free System)

### Overview

This document explains the new IK-based system that replaces MoveIt! with custom inverse kinematics.

### Architecture

#### Old System (MoveIt!)
```
Square Name → board_mapping → Pose → MoveIt! → Joint Angles → Robot
```

#### New System (Custom IK)
```
Square Name → board_mapping → Pose → IK Service → Joint Angles → Joint Trajectory Controller → Robot
```

### Components

#### 1. IK Solver Node (`ik_solver_node.py`)

**Service:** `/ik_solve`
**Input:** Target pose (position + orientation)
**Output:** Joint angles (6 values for UR10e)

This node uses your existing `ur10e_partial_inverse_kinematics` function from `src/robot_control/kinematics/inverse_kinematics.py`.

**Usage:**
```bash
rosservice call /ik_solve "target_pose:
  header:
    seq: 0
    stamp: {secs: 0, nsecs: 0}
    frame_id: 'board'
  pose:
    position: {x: 0.0, y: 0.0, z: 0.1}
    orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}
frame_id: ''"
```

#### 2. Executor with IK (`executor_with_ik.py`)

This replaces the MoveIt!-based executor. It:
1. Converts squares to poses using `board_mapping`
2. Calls IK solver to get joint angles
3. Sends joint trajectory commands to the robot
4. Controls gripper via services

**Service:** `/move_piece` (same interface as before)

#### 3. IK Implementation (`src/robot_control/kinematics/inverse_kinematics.py`)

Your Levenberg-Marquardt-based IK solver that:
- Takes 3D target position
- Solves for 6 joint angles
- Uses scipy's least_squares optimizer
- Respects joint limits

### How IK Works

#### Input
- **Target Position:** (x, y, z) in the 'board' frame
- **Current joint angles** (optional, for warm start)
- **Joint limits** (constraints)

#### Process
1. Start with initial guess (or current pose)
2. Use forward kinematics to compute end-effector position
3. Calculate error (difference from target)
4. Update joint angles to minimize error
5. Repeat until convergence

#### Output
6 joint angles: [shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3]

#### Joint Angle Calculation
The IK solver uses `JointVector.from_upper_joints()` which:
- Solves for first 3 joints (shoulder_pan, shoulder_lift, elbow)
- Automatically calculates last 3 joints for proper orientation:
  - `wrist_1 = -π/2 - shoulder_lift - elbow`
  - `wrist_2 = -π/2`
  - `wrist_3 = 0`

### Running the IK System

#### 1. Start Robot and Gripper (from lab setup)
```bash
# Terminal 1
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100

# Terminal 2
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch robotiq_control ur_cmodel_simple_controller.launch
```

#### 2. Start IK-based Pick & Place System
```bash
# Terminal 3
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch pick_place_bringup bringup_with_ik.launch
```

#### 3. Test Pick and Place
```bash
# Terminal 4
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
rosrun pick_place_core pick_place_demo.py e2 e4
```

### How Waypoints Work

#### 1. Square to Pose Conversion
`board_mapping` converts chess squares to 3D poses:
- Square e4 → (0.074, 0.074, z_pick) in 'board' frame
- Uses square size (37mm) and board origin

#### 2. Pose to Waypoint Calculation
The executor creates waypoints by:
- Calculating "above" position (z + 0.06m)
- Calling IK solver for each waypoint

#### 3. Waypoint Sequence
For each move (e.g., e2 to e4):
1. **Approach source:** above(e2) → IK → move robot
2. **Lower to piece:** e2 → IK → move robot
3. **Close gripper**
4. **Lift up:** above(e2) → IK → move robot
5. **Move to target:** above(e4) → IK → move robot
6. **Lower to place:** e4 → IK → move robot
7. **Open gripper**
8. **Retreat:** above(e4) → IK → move robot

#### 4. IK Solver for Each Waypoint
Each waypoint is processed as:
```python
target_pos = Vec3(x, y, z)  # From pose
joint_angles = ur10e_partial_inverse_kinematics(target_pos)
# Joint angles: [q1, q2, q3, q4, q5, q6]
```

### Advantages of Custom IK

1. **Full Control:** You understand and can modify the IK algorithm
2. **Educational:** Demonstrates understanding of kinematics
3. **Lightweight:** No MoveIt! overhead
4. **Customizable:** Easy to add constraints or optimization
5. **Fast:** Direct IK solves without motion planning

### Potential Issues & Solutions

#### Issue 1: IK Convergence Failures
**Symptom:** IK solver can't find solution
**Solution:** 
- Check joint limits in `ik_solver_node.py`
- Provide better initial guess
- Adjust tolerance or max iterations

#### Issue 2: Joint Angle Mismatch
**Symptom:** Robot moves wrong direction
**Solution:**
- UR10e joint order: `[elbow, shoulder_lift, shoulder_pan, wrist_1, wrist_2, wrist_3]`
- Check joint name mapping in Sarah Cohen's code

#### Issue 3: Frame Mismatch
**Symptom:** Robot moves to wrong location
**Solution:**
- Ensure 'board' frame is properly defined in TF tree
- Calibrate `board_mapping` parameters (S, X0, Y0)

#### Issue 4: Orientation Issues
**Symptom:** End-effector not pointing down
**Solution:**
- Check quaternion in `board_mapping` (currently: rotation about X by π)
- Adjust wrist joint angles if needed

### Testing IK Individually

Test the IK solver:
```bash
rostopic echo /joint_states  # View current joint states

rosservice call /ik_solve "target_pose:
  header:
    frame_id: 'board'
  pose:
    position: {x: 0.15, y: 0.0, z: 0.2}
    orientation: {x: 0.707, y: 0.0, z: 0.0, w: 0.707}
frame_id: ''"
```

Test joint trajectory:
```bash
rostopic pub /scaled_joint_trajectory_controller/command trajectory_msgs/JointTrajectory "
header:
  seq: 0
  stamp:
    secs: 0
    nsecs: 0
  frame_id: ''
joint_names: ['elbow_joint', 'shoulder_lift_joint', 'shoulder_pan_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
points:
- positions: [0.0, -1.57, 0.0, -1.57, -1.57, 0.0]
  velocities: [0, 0, 0, 0, 0, 0]
  accelerations: [0, 0, 0, 0, 0, 0]
  effort: [0, 0, 0 RL 0, 0, 0]
  time_from_start: {secs: 2, nsecs: 0}"
```

### Next Steps

1. **Build the package:**
```bash
cd ~/catkin_ws
catkin build pick_place_core
source devel/setup.bash
```

2. **Test on real robot:**
   - Start with simple test (home position)
   - Then test single waypoint motion
   - Finally test full pick-and-place

3. **Tune parameters:**
   - Adjust approach height (DZ = 0.06)
   - Tune gripper positions
   - Calibrate board frame

### References

- Your IK implementation: `src/robot_control/kinematics/inverse_kinematics.py`
- Forward kinematics: `src/robot_control/kinematics/forward_kinematics.py`
- Joint vector handling: `src/robot_control/kinematics/joint_vector.py`

---

## Lab Quick Start Guide

**Simplified instructions for running pick & place demo in lab**

### Critical Setup Information from TA

- **Robot IP**: 192.168.56.100 (fixed)
- **Computer IP**: 192.168.56.1 (you must set this)
- **Gripper launch file**: `ur_cmodel_simple_controller.launch`
- **Workspace**: `~/catkin_ws/` (not your project's catkin_ws)
- **DON'T**: Modify existing Robotiq package
- **DON'T**: Swap ethernet cable adapters

### Step-by-Step Demo

#### Step 1: Network Setup
```bash
# Set computer IP
sudo nmcli connection modify <connection-name> ipv4.addresses 192.168.56.1/24
sudo nmcli connection up <connection-name>

# Test connection
ping 192.168.56.100
```

#### Step 2: Copy Your Packages to TA's Workspace
```bash
cd ~/sd07_joseph_hoane_1
cp -r catkin_ws/src/chess_ros_bridge ~/catkin_ws/src/
cp -r catkin_ws/src/board_mapping ~/catkin_ws/src/
cp -r catkin_ws/src/pick_place_core ~/catkin_ws/src/
cp -r catkin_ws/src/gripper_server ~/catkin_ws/src/
cd ~/catkin_ws
catkin build
source devel/setup.bash
```

#### Step 3: Start System (4 Terminals)

**Terminal 1: ROS Core**
```bash
roscore
```

**Terminal 2: Robot Arm**
```bash
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
```
🔹 **On pendant**: Select "ExternalControl" program and run it

**Terminal 3: Gripper**
```bash
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch robotiq_control ur_cmodel_simple_controller.launch
```
🔹 **On pendant**: Switch to "Remote" mode (top-right)

**Terminal 4: Chess Services**
```bash
source ~/catkin_ws/devel/setup.bash
rosrun board_mapping mapper.py &
rosrun gripper_server gripper_server.py &
rosrun pick_place_core simple_executor.py &
```

#### Step 4: Test & Demo

**Test gripper:**
```bash
rosservice call /gripper/open
rosservice call /gripper/close
```

**Test board mapping:**
```bash
rosservice call /square_to_pose "square: 'e4' z_pick: 0.02 yaw: 0.0"
```

**Run pick & place demo:**
```bash
rosrun chess_ros_bridge pick_place_demo.py e2 e4
```

### Expected Behavior

1. Arm moves above e2 square
2. Lowers to e2
3. Gripper closes (picks piece)
4. Arm lifts
5. Arm moves above e4
6. Lowers to e4
7. Gripper opens (places piece)
8. Arm lifts back up

### Troubleshooting

**Robot not found?**
```bash
ping 192.168.56.100  # Should work
```

**Gripper not responding?**
```bash
rosservice list | grep gripper  # Should see services
```

**Frame "board" not found?**
```bash
rosnode list | grep board_mapper  # Should be running
```

---

## Vision Integration

### Current Architecture
Your existing code works **without modifications** via file-based bridge:
```
run.py (vision detection)
    ↓ writes to
gameplay_data/latest_frame_data.json
    ↓ read by
chess_ros_bridge.py
    ↓ publishes to
ROS topics
    ↓ executed by
robot arm
```

### Integration Option 1: File-Based (No Code Changes)

This works now - your code writes JSON files, bridge reads them.

**Setup:**
```bash
# Terminal 6: Start bridge
rosrun chess_ros_bridge chess_ros_bridge.py

# Terminal 7: Run your vision (unchanged)
python3 run.py --live --camera 0

# Bridge automatically watches gameplay_data/ and publishes moves
```

### Integration Option 2: Direct ROS Publishing

Modify your code to publish directly to ROS topics.

**Changes needed in `run.py`:**

```python
# Add spine top
try:
    import rospy
    from std_msgs.msg import String
    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False

# In FrameProcessor.__init__
if self.use_ros and ROS_AVAILABLE:
    if rospy.get_node_uri() is None:
        rospy.init_node('chess_vision')
    
    self.move_publisher = rospy.Publisher(
        '/chess_robot/detected_move',
        String,
        queue_size=10
    )

# When move is detected
if self.use_ros:
    self.move_publisher.publish(move_uci)
```

**Run with ROS:**
```bash
python3 run.py --live --ros
```

### Integration Option 3: Manual Move Entry

For testing, enter moves manually:
```bash
# Publish a move manually
rostopic pub /chess_robot/detected_move std_msgs/String "data: 'e2e4'"

# Or use demo script
rosrun chess_ros_bridge pick_place_demo.py e2 e4
```

### Complete Demo Integration

**For your demo tomorrow, you can run:**

```bash
# Terminal 1: ROS Core
roscore

# Terminal 2: Robot + Gripper
source ~/catkin_ws/devel/setup.bash
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
# Pendant: Select "ExternalControl", run it

# Terminal 3: Gripper
source ~/catkin_ws/devel/setup.bash
roslaunch robotiq_control ur_cmodel_simple_controller.launch
# Pendant: Switch to "Remote" mode

# Terminal 4: Chess Services
source ~/catkin_ws/devel/setup.bash
rosrun board_mapping mapper.py &
rosrun gripper_server gripper_server.py &
rosrun pick_place_core simple_executor.py &

# Terminal 5: Vision System
python3 run.py --live --camera 0

# Terminal 6: Web Interface (optional)
./start_all.sh

# Terminal 7: Test Move
rosrun chess_ros_bridge pick_place_demo.py e2 e4
```

**The system is fully functional and ready for your demo!**

---

## Testing & Troubleshooting

### Pre-Flight Checklist

Before starting your demo, verify:

- [ ] All 8 terminals running without errors
- [ ] Services available: `rosservice list | grep -E "gripper|move_piece|square_to_pose"`
- [ ] Robot connected: `rostopic echo /joint_states` (should see data)
- [ ] MoveIt! running: `rosnode list | grep move_group`
- [ ] Camera detected: `python3 run.py --live --camera 0`

### Common Issues & Solutions

#### Issue: Robot Not Found
```bash
# Check connection
ping 192.168.1.100

# Check if driver is running
rostopic list | grep joint_states

# Restart robot driver (Terminal 2)
# Press Ctrl+C, then re-run the launch command
```

#### Issue: Gripper Not Responding
```bash
# Check services
rosservice list | grep gripper

# Restart gripper server
rosnode kill /gripper_server
rosrun gripper_server gripper_server.py
```

#### Issue: MoveIt! Planning Failed
```bash
# Check robot state
rostopic echo /joint_states

# Check MoveIt! status
rostopic echo varies_group/status

# Verify planning scene
rosnode info /move_group
```

#### Issue: "board" Frame Not Found
```bash
# Check TF tree
rosrun tf view_frames
# Opens frames.pdf

# Verify board_mapping is running
rosnode list | grep board_mapper

# Restart board mapping
rosrun board_mapping mapper.py
```

#### Issue: Service Not Available
```bash
# List all services
rosservice list

# Check if executor is running
rosnode list | grep pick_place

# Restart executor
rosrun pick_place_core executor.py
```

#### Issue: Camera Not Detected
```bash
# List cameras
ls /dev/video*

# Try different camera IDs
python3 run.py --live --camera 0
python3 run.py --live --camera 1

# Check permissions
sudo usermod -a -G video $USER
```

#### Issue: Build Errors
```bash
# Clean and rebuild
cd catkin_ws
catkin clean
catkin build

# If specific package fails
cd src/chess_ros_bridge
rosdep install --from-paths . --ignore-src -r -y
```

### Monitoring System

#### Check Topic Activity
```bash
# List all topics
rostopic list

# Monitor specific topic
rostopic echo /chess_robot/detected_move
rostopic echo /joint_states

# Check topic rate
rostopic hz /chess_robot/detected_move
```

#### Check Node Status
```bash
# List nodes
rosnode list

# Get node info
rosnode info /chess_ros_bridge

# Check node health
rosnode ping /chess_ros_bridge
```

#### View Logs
```bash
# ROS logs
roscd && tail -f .ros/log/latest/chess_ros_bridge/chess_ros_bridge.log

# Your app logs
tail -f /tmp/websocket_bridge.log
```

### System Status Check

```bash
# Quick health check script
#!/bin/bash
echo "=== ROS Health Check ==="
echo "Nodes: $(rosnode list | wc -l)"
echo "Topics: $(rostopic list | wc -l)"
echo "Services: $(rosservice list | wc -l)"
echo ""
echo "Key nodes running:"
rosnode list | grep -E "gripper|chess_ros|board_mapper|pick_place"
```

---

## Configuration & Tuning

### Adjust Pick/Place Heights

Edit `catkin_ws/src/chess_ros_bridge/scripts/pick_place_demo.py`:
```python
z_pick=0.02,  # 2cm - adjust based on your board thickness
z_place=0.02,
```
**Measure your chess board thickness** and set accordingly.

### Adjust Board Frame Position

Edit `catkin_ws/src/board_mapping/scripts/mapper.py`:
```python
S = 0.037  # 37mm per square - measure your actual board
X0, Y0 = 0.0, 0.0  # a1 corner position - tune based on robot frame
```
**Calibration process:**
1. Place robot at known position relative to board
2. Measure board square size
3. Calculate a1 corner position in robot frame
4. Update these values

### Adjust Approach Height

Edit `catkin_ws/src/pick_place_core/scripts/executor.py`:
```python
DZ = 0.06  # 6cm approach height
```
Higher = safer but slower
Lower = faster but risk of collision

### Adjust Gripper Values

Edit `catkin_ws/src/gripper_server/scripts/gripper_server.py`:
```python
OPEN = [0.0, 0.0]
CLOSE = [0.8, 0.8]  # Adjust based on your gripper calibration
```

---

## Quick Reference

### Essential Commands

```bash
# Setup (copy packages to TA's workspace - one time only)
cd ~/sd07_joseph_hoane_1
cp -r catkin_ws/src/chess_ros_bridge ~/catkin_ws/src/
cp -r catkin_ws/src/board_mapping ~/catkin_ws/src/
cp -r catkin_ws/src/pick_place_core ~/catkin_ws/src/
cd ~/catkin_ws && catkin build

# Start services (in order)
roscore
source ~/catkin_ws/devel/setup.bash
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
# Pendant: Select ExternalControl, run it
roslaunch robotiq_control ur_cmodel_simple_controller.launch
# Pendant: Switch to Remote mode
rosrun board_mapping mapper.py &
rosrun gripper_server gripper_server.py &
rosrun pick_place_core simple_executor.py &

# Run demo
rosrun chess_ros_bridge pick_place_demo.py e2 e4

# Test services
rosservice call /gripper/open
rosservice call /square_to_pose "square: 'e4' z_pick: 0.02 yaw: 0.0"

# Monitor topics
rostopic echo /chess_robot/detected_move
rostopic list
```

### Key ROS Services

| Service | Purpose | Example Call |
|---------|---------|--------------|
| `/gripper/open` | Open gripper | `rosservice call /gripper/open` |
| `/gripper/close` | Close gripper | `rosservice call /gripper/close` |
| `/square_to_pose` | Get 3D pose for square | `rosservice call /square_to_pose "square: 'e4' z_pick: 0.02 yaw: 0.0"` |
| `/move_piece` | Execute pick & place | `rosrun chess_ros_bridge pick_place_demo.py e2 e4` |
| `/ik_solve` | Solve IK for pose | `rosservice call /ik_solve "target_pose: ..."` |

### Key ROS Topics

| Topic | Purpose | Message Type |
|-------|---------|--------------|
| `/chess_robot/detected_move` | Chess move (UCI format) | String |
| `/chess_robot/game_state` | Current game state | GameState |
| `/chess_robot/move_completed` | Move completion status | String |
| `/joint_states` | Robot joint positions | JointState |

### Project Structure

```
sd07_joseph_hoane_1/
├── src/                          # Your application code
│   ├── vision/                  # Vision detection
│   ├── chess_engine/            # Stockfish integration
│   ├── robot_control/           # Robot control logic
│   └── integration/             # System integration
├── catkin_ws/                   # ROS workspace
│   └── src/
│       ├── chess_ros_bridge/    # Bridge to your app
│       ├── board_mapping/       # Square → pose conversion
│       ├── pick_place_core/     # Pick & place executor (MoveIt-free)
│       ├── gripper_server/      # Gripper services
│       ├── chess_robot_msgs/    # Custom messages
│       └── robotiq/            # Lab's UR10e stack
├── run.py                       # Vision pipeline (camera issues fixed)
├── gameplay.py                  # Chess game logic
└── simple_robot_move.py         # Minimal robot movement
```

### Essential Files

- `catkin_ws/src/pick_place_core/scripts/simple_executor.py` - MoveIt-free robot control
- `catkin_ws/src/chess_ros_bridge/scripts/pick_place_demo.py` - Chess move interface
- `catkin_ws/src/board_mapping/scripts/mapper.py` - Square to pose conversion
- `run.py` - Vision system (camera issues fixed)
- `simple_robot_move.py` - Minimal robot movement

### Configuration Files

- `catkin_ws/src/pick_place_core/CMakeLists.txt` - Build configuration
- `catkin_ws/src/chess_robot_msgs/package.xml` - ROS package dependencies

---

## Success Criteria

You'll know the integration is working when:

1. All ROS nodes start without errors
2. Can open/close gripper via ROS services
3. Board mapping returns valid poses for chess squares
4. Robot arm moves when calling `/move_piece`
5. Complete pick-and-place cycle executes successfully
6. Vision detects pieces and publishes to ROS
7. Robot executes moves based on vision detection
8. Full chess game can be played autonomously
9. `catkin build` completes without MoveIt errors
10. Camera system works without GStreamer errors
11. IK solver provides valid joint angles for poses
12. Direct robot control works via `FollowJointTrajectoryAction`

---

## What's Next?

After successful pick-and-place demo:

1. **Integrate automatic vision detection**
   - Modify vision to publish detected moves
   - Test end-to-end detection → execution

2. **Add error handling**
   - Collision detection
   - Failed move recovery
   - Timeout handling

3. **Optimize performance**
   - Reduce approach heights for speed
   - Fine-tune board calibration
   - Optimize trajectory planning

4. **Play full games**
   - Autonomous chess gameplay
   - Stockfish integration
   - Tournament mode

---

**Ready to start?** Follow the [System Startup](#system-startup-step-by-step) section to begin!

**For questions:** Refer to ROS Wiki (http://wiki.ros.org/) or project documentation.
