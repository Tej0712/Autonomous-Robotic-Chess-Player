# Chess Robot System

## Team Members
- **Abhay Prasanna Rao**
- **Logan Becker** 
- **Umesh Sai Teja Poola**
- **Neha Tirunagiri** 

## Project Information
- **Client**: Dr. Bowen Weng
- **Course**: COM S 402C Senior Design
- **Semester**: Fall 2025
- **Project Type**: Autonomous Robotic Chess System

## Quick Start

### 1. Setup Environment
```bash
cd sd07_joseph_hoane_1
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
pip install -r requirements.txt
```

### 2. Install Stockfish
```bash
# Linux: Install system-wide
sudo apt-get install stockfish

# Or download and place in bin/ directory
# Make executable: chmod +x bin/stockfish
```

### 3. Start the System
```bash
# Option 1: Use startup script
./start_all.sh

# Option 2: Manual startup
# Terminal 1: WebSocket bridge
python3 src/websocket/vision_gameplay_bridge.py

# Terminal 2: Web server
cd src/web_interface && python3 -m http.server 8080

# Terminal 3: Vision pipeline
python3 run.py --live --camera 0
```

### 4. Access Web Interface
Open browser: **http://localhost:8080**

## System Components

### Vision Pipeline (`run.py`)
Main vision processing script with live camera detection:
- Board corner detection with multiple fallback methods
- YOLO-based piece recognition
- Homography transformation for coordinate mapping
- FEN generation for chess board state
- Automatic frame capture (every 3 seconds)
- Manual frame capture (press 's')

**Usage:**
```bash
python3 run.py --live --camera 0        # Live detection
python3 run.py --calibrate              # Camera calibration
python3 run.py --static                  # Process static images
```

**Hotkeys (live mode):**
- `q/ESC` - Quit
- `s` - Capture frame manually
- `a` - Toggle auto-capture
- `c` - Toggle corner overlay
- `p` - Toggle piece overlay

### Web Interface
Real-time chess gameplay interface with:
- Live camera feed streaming
- Interactive chess board
- Stockfish engine integration
- Robot control panel
- Waypoint management

**Files:**
- `src/web_interface/index.html` - Main interface
- `src/web_interface/script.js` - Frontend logic
- `src/web_interface/styles.css` - ISU-themed styling

### WebSocket Bridge (`src/websocket/vision_gameplay_bridge.py`)
Handles communication between:
- Vision pipeline (via JSON files)
- Web interface (via WebSocket)
- Chess engine (Stockfish)
- Robot control system

## ROS Integration

### Prerequisites
- **Operating System**: Ubuntu 20.04 LTS
- **ROS Version**: ROS Noetic (ROS1)
- **Python**: Version 3.8+
- UR10e robot accessible via network
- Robotiq gripper connected to robot
- **Network Configuration**:
  - Robot IP: **192.168.56.100** (fixed)
  - Computer IP: **192.168.56.1** (you must set this)

### ROS Installation (Ubuntu 20.04)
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

# Setup environment
echo "source /opt/ros/noetic/setup.bash" >> ~/.bashrc
source ~/.bashrc

# Install additional packages
sudo apt install ros-noetic-ur-robot-driver ros-noetic-robotiq python3-catkin-tools
```

### Build ROS Workspace
```bash
cd catkin_ws
catkin build
source devel/setup.bash

# Add to bashrc for convenience
echo "source ~/sd07_joseph_hoane_1/catkin_ws/devel/setup.bash" >> ~/.bashrc
```

### Complete ROS System Startup

**Terminal 1: ROS Core**
```bash
roscore
```

**Terminal 2: Robot Driver**
```bash
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100
```
**On pendant**: Select "ExternalControl" program and run it

**Terminal 3: Gripper Control**
```bash
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
roslaunch robotiq_control ur_cmodel_simple_controller.launch
```
**On pendant**: Switch to "Remote" mode (top-right)

**Terminal 4: Chess Services**
```bash
source ~/catkin_ws/devel/setup.bash
rosrun board_mapping mapper.py &
rosrun gripper_server gripper_server.py &
rosrun pick_place_core simple_executor.py &
```

**Terminal 5: Vision System (Optional)**
```bash
cd ~/sd07_joseph_hoane_1
source venv/bin/activate
python3 run.py --live --camera 0
```

**Terminal 6: Web Interface (Optional)**
```bash
cd ~/sd07_joseph_hoane_1
./start_all.sh
```

### ROS Scripts Reference

#### Manual Robot Movement
```bash
# Move to specific joint angles
rosrun chess_ros_bridge move_robot_manual.py <elbow> <shoulder_lift> <shoulder_pan> <wrist_1> <wrist_2> <wrist_3> [duration] [--direct]

# Example
rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19

# With custom duration
rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19 5.0

# Interactive mode
rosrun chess_ros_bridge move_robot_manual.py --interactive

# Get current position
rosrun chess_ros_bridge move_robot_manual.py --current
```

**Joint Order:**
```
[elbow_joint, shoulder_lift_joint, shoulder_pan_joint, 
 wrist_1_joint, wrist_2_joint, wrist_3_joint]
```

#### Chess Move Execution
```bash
# Execute chess move (pick-and-place)
rosrun chess_ros_bridge chess_move_executor.py a1 b1

# Move to specific square position
rosrun chess_ros_bridge chess_move_executor.py a1 hover
rosrun chess_ros_bridge chess_move_executor.py a1 drop

# Execute move with custom duration
rosrun chess_ros_bridge chess_move_executor.py e2 e4 5.0
```

#### Waypoint Calibration
```bash
# Start waypoint calibrator
rosrun chess_ros_bridge waypoint_calibrator.py

# Menu options:
# 1 - List waypoints
# 2 - Test waypoint
# 3 - Save current position
# 6 - Test sequence (home → hover → home)
# 8 - List chess square waypoints
# 9 - Save current position as chess square waypoint
# 10 - Test chess square waypoint
```

#### IK/FK Testing
```bash
# Test IK/FK solver (default: b1 -> b2)
rosrun chess_ros_bridge test_ik_fk.py

# Test specific squares
rosrun chess_ros_bridge test_ik_fk.py a1 a2

# Test without moving robot
rosrun chess_ros_bridge test_ik_fk.py --no-move
```

#### Vision-Robot Integration
```bash
# Manual move execution
rosrun chess_ros_bridge vision_robot_integration.py --manual e2 e4

# Automatic integration (watches vision data)
rosrun chess_ros_bridge vision_robot_integration.py
```

#### Board Corners Sequence
```bash
# Execute board corners sequence
rosrun chess_ros_bridge board_corners_sequence.py

# With direct publish mode
rosrun chess_ros_bridge board_corners_sequence.py --direct

# With gripper control
rosrun chess_ros_bridge board_corners_sequence.py --direct --gripper
```

### ROS Services

| Service | Purpose | Example Call |
|---------|---------|--------------|
| `/gripper/open` | Open gripper | `rosservice call /gripper/open` |
| `/gripper/close` | Close gripper | `rosservice call /gripper/close` |
| `/square_to_pose` | Get 3D pose for square | `rosservice call /square_to_pose "square: 'e4' z_pick: 0.02 yaw: 0.0"` |
| `/move_piece` | Execute pick & place | `rosservice call /move_piece "from_square: 'e2' to_square: 'e4'"` |
| `/ik_solve` | Solve IK for pose | `rosservice call /ik_solve "target_pose: ..."` |

### ROS Topics

| Topic | Purpose | Message Type |
|-------|---------|--------------|
| `/chess_robot/detected_move` | Chess move (UCI format) | String |
| `/chess_robot/game_state` | Current game state | GameState |
| `/chess_robot/move_completed` | Move completion status | String |
| `/joint_states` | Robot joint positions | JointState |
| `/scaled_joint_trajectory_controller/command` | Joint trajectory commands | JointTrajectory |

### Common Waypoints

**Safe Home Position:**
```bash
rosrun chess_ros_bridge move_robot_manual.py 0.0 -1.57 0.0 -1.57 0.0 0.0
```

**Board Hover:**
```bash
rosrun chess_ros_bridge chess_move_executor.py board_hover hover
```

## Project Structure

```
sd07_joseph_hoane_1/
├── run.py                    # Main vision pipeline script
├── start_all.sh              # Startup script
├── check_system.py          # System status checker
├── requirements.txt         # Python dependencies
│
├── bin/                     # Executables
│   └── stockfish            # Chess engine binary
│
├── config/                  # Configuration files
│   ├── calibration/        # Camera calibration data
│   ├── chess_square_waypoints.json  # Robot waypoints for chess squares
│   └── robot_waypoints.json # General robot waypoints
│
├── catkin_ws/               # ROS workspace
│   └── src/
│       ├── chess_ros_bridge/    # Bridge to your app
│       ├── board_mapping/       # Square → pose conversion
│       ├── pick_place_core/     # Pick & place executor
│       ├── gripper_server/      # Gripper services
│       └── chess_robot_msgs/    # Custom messages
│
├── src/
│   ├── vision/              # Computer vision components
│   │   ├── enhanced_chessboard_detector.py
│   │   ├── enhanced_homography_transformer.py
│   │   ├── integrated_chess_detector.py
│   │   └── enhanced_calibration_system.py
│   │
│   ├── chess_engine/        # Chess engine integration
│   │   └── stockfish_wrapper.py
│   │
│   ├── websocket/           # WebSocket communication
│   │   ├── vision_gameplay_bridge.py
│   │   └── vision_data_bridge.py
│   │
│   ├── web_interface/       # Web UI
│   │   ├── index.html
│   │   ├── script.js
│   │   └── styles.css
│   │
│   └── robot_control/       # Robot kinematics and control
│       └── kinematics/
│
├── Model/                   # YOLO model weights
│   └── Retrained_best.pt
│
├── gameplay_data/           # Game state and vision data
│   ├── game_state.json
│   └── latest_frame_data.json
│
└── test_results/            # Vision processing outputs
    └── live_detection/
```

## Key Features

### Vision System
- Multi-method board detection with automatic fallback
- YOLO piece recognition (12 classes: white/black pieces)
- Real-time camera processing
- Automatic and manual frame capture
- FEN notation generation

### Robot Control
- Waypoint-based movement system
- Inverse/Forward kinematics solver
- Pick-and-place sequences for chess moves
- Support for all 64 chess squares (hover and drop positions)
- Direct joint control for manual movement

### Chess Engine
- Stockfish integration via python-chess
- Configurable skill levels
- Move validation and game state management

### Web Interface
- Real-time camera feed streaming
- Interactive chess board
- Robot control panel
- Waypoint management
- ISU-themed UI (Cardinal red and Gold)

## Configuration

### Waypoints
Robot positions are stored in:
- `config/robot_waypoints.json` - General positions (home, board_hover, etc.)
- `config/chess_square_waypoints.json` - Chess square positions (a1-h8, hover/drop)

### Camera Calibration
Calibration data stored in:
- `config/calibration/camera_calibration.json`
- `config/calibration/board_corners.json`

### Board Mapping Parameters
Edit `catkin_ws/src/board_mapping/scripts/mapper.py`:
```python
S = 0.037  # 37mm per square - measure your actual board
X0, Y0 = 0.0, 0.0  # a1 corner position - tune based on robot frame
```

### Pick/Place Heights
Edit `catkin_ws/src/chess_ros_bridge/scripts/chess_move_executor.py`:
```python
z_pick=0.02,  # 2cm - adjust based on your board thickness
z_place=0.02,
```

## Troubleshooting

### Stockfish Not Found
```bash
# Install system-wide (Linux)
sudo apt-get install stockfish

# Or download binary to bin/ and make executable
chmod +x bin/stockfish
```

### ROS Node Initialization Errors
If you see `rospy.init_node() has already been called`:
- Ensure only one ROS node initializes per process
- Scripts use safe initialization that checks for existing nodes

### Robot Not Found
```bash
# Check connection
ping 192.168.56.100

# Check if driver is running
rostopic list | grep joint_states

# Verify network configuration
ip addr show
```

### Gripper Not Responding
```bash
# Check services
rosservice list | grep gripper

# Test gripper
rosservice call /gripper/open
rosservice call /gripper/close

# Verify gripper is in "Remote" mode on pendant
```

### Robot Moves to Wrong Position
- Verify joint order: `[elbow, shoulder_lift, shoulder_pan, wrist_1, wrist_2, wrist_3]`
- Check waypoint calibration
- Verify board frame position

### Camera Not Detected
```bash
# List cameras
ls /dev/video*

# Try different camera IDs
python3 run.py --live --camera 0
python3 run.py --live --camera 1

# Check permissions
sudo usermod -a -G video $USER
```

### Web Interface Not Loading
```bash
# Check if services are running
python3 check_system.py

# Restart services
./start_all.sh
```

### Vision Pipeline Issues
- Ensure camera is connected and accessible
- Check camera permissions
- Verify calibration data exists in `config/calibration/`

### Build Errors
```bash
# Clean and rebuild
cd catkin_ws
catkin clean
catkin build

# If specific package fails
cd src/chess_ros_bridge
rosdep install --from-paths . --ignore-src -r -y
```

## System Status

Check system status:
```bash
python3 check_system.py
```

This verifies:
- WebSocket bridge (port 8765)
- Web server (port 8080)
- Vision pipeline process

### Monitor ROS System
```bash
# List all topics
rostopic list

# Monitor specific topic
rostopic echo /chess_robot/detected_move
rostopic echo /joint_states

# List nodes
rosnode list

# Check services
rosservice list
```

## Testing Individual Components

### Test Gripper
```bash
rosservice call /gripper/open
rosservice call /gripper/close
```

### Test Board Mapping
```bash
rosservice call /square_to_pose "square: 'e4' z_pick: 0.02 yaw: 0.0"
```

### Test Robot Movement
```bash
# Get current position
rosrun chess_ros_bridge move_robot_manual.py --current

# Move to test position
rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19
```

### Test Chess Move
```bash
rosrun chess_ros_bridge chess_move_executor.py e2 e4
```

## Safety Notes

**Always verify joint angles before moving**
- Check workspace limits
- Start with slow movements (longer duration)
- Use `--current` to see where robot is before moving

**Test in small increments**
- Move to intermediate positions first
- Verify robot is responding correctly
- Keep emergency stop accessible


# 🚀 ROS 1 (Noetic) — UR10e + Robotiq 2F-85 Pick & Place System

### **Docker-Based Development (macOS / Windows / Linux)**

*Senior Design Team — sd07_joseph_hoane_1*

---

## 📌 Why Docker?

ROS 1 **Noetic** runs only on **Ubuntu 20.04**.
Teammates using macOS/Windows cannot install Noetic natively.

To ensure identical behavior across all laptops, we use:

✔ Docker (Ubuntu 20.04)
✔ ROS Noetic + MoveIt
✔ Shared catkin workspace mounted inside the container

This guarantees consistent results across the team.

---

## 📁 Project Structure

```
sd07_joseph_hoane_1/
├── catkin_ws/               ← ROS Noetic workspace (shared in Docker)
│   ├── src/
│   │   ├── pick_place_bringup/   # UR10e + MoveIt launch files
│   │   ├── board_mapping/        # Map chess squares → 3D coordinates
│   │   ├── robotiq_control/      # Gripper open/close services
│   │   └── pick_place_core/      # Pick & Place Executor (MoveIt)
│   ├── build/ (ignored)
│   ├── devel/ (ignored)
│   └── logs/  (ignored)
└── src/                         ← Vision, engine, webapp, Stockfish, etc.
```

### .gitignore entries (put inside `catkin_ws/.gitignore`)

```
build/
devel/
install/
logs/
**/__pycache__/
*.pyc
.vscode/
.venv/
```

---

# 🛠️ ONE-TIME SETUP (macOS / Windows)

## 1. Install Docker Desktop

[https://www.docker.com/products/docker-desktop/](https://www.docker.com/products/docker-desktop/)

Make sure Docker Desktop is running.

---

## 2. Set your project path in terminal

macOS (zsh):

```bash
REPO="$HOME/Documents/Fall2025/Coms4020/sd07_joseph_hoane_1"
```

Windows PowerShell:

```powershell
$REPO="$HOME\Documents\Fall2025\Coms4020\sd07_joseph_hoane_1"
```

---

## 3. Create the ROS Noetic container (ONE TIME)

```bash
docker run -it --name ros1-dev \
  --net=host \
  -v "$REPO/catkin_ws":/root/catkin_ws \
  --platform=linux/amd64 \
  osrf/ros:noetic-desktop-full bash
```

You are now inside Ubuntu 20.04 with ROS Noetic.

---

## 4. Install ROS tools inside the container (ONE TIME)

Inside container (`root@docker-desktop:/#`):

```bash
source /opt/ros/noetic/setup.bash

apt update
apt install -y python3-catkin-tools python3-rosdep build-essential \
  ros-noetic-moveit ros-noetic-eigenpy python3-numpy
```

---

## 5. Initialize rosdep (ONE TIME)

```bash
rosdep init || true
rosdep update
```

If you see warnings about “running as root” — ignore, this is normal in Docker.

---

## 6. Initialize and build the workspace (ONE TIME)

```bash
cd /root/catkin_ws
catkin init
catkin build
```

---

## 7. Auto-source ROS every time the container opens

```bash
echo "source /opt/ros/noetic/setup.bash" >> ~/.bashrc
echo "source /root/catkin_ws/devel/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

---

# 🟢 DAILY DEVELOPMENT WORKFLOW

You will use **three terminals**.

---

## ✔ **Step 1 — Start the container** (macOS / Windows)

Open a terminal:

```bash
docker start ros1-dev
docker exec -it ros1-dev bash
```

---

## ✔ **Step 2 — Terminal 1: Run ROS master**

Inside container:

```bash
roscore
```

Leave this running.

---

## ✔ **Step 3 — Terminal 2: Board Mapper Node**

On macOS/Windows:

```bash
docker exec -it ros1-dev bash
```

Inside container:

```bash
rosrun board_mapping mapper.py
```

Optional test:

```bash
rosservice call /square_to_pose "square: 'e2', z_pick: 0.02, yaw: 0.0"
```

---

## ✔ **Step 4 — Terminal 2 (Tab 2): Robotiq Gripper Server**

```bash
docker exec -it ros1-dev bash
```

Inside container:

```bash
rosrun robotiq_control gripper_server.py
```

---

## ✔ **Step 5 — Terminal 3: Pick & Place Executor**

```bash
docker exec -it ros1-dev bash
```

Inside container:

```bash
rosrun pick_place_core executor.py
```

This launches MoveIt motion planning for the UR10e and executes pick-and-place motions.

---

# 🧪 Verification Tests

### Test mapping

```bash
rosservice call /square_to_pose "square: 'a1', z_pick: 0.02, yaw: 0.0"
```

### Test gripper

```bash
rosservice call /gripper/open "{}"
rosservice call /gripper/close "{}"
```

### Test MoveIt (CLI)

```bash
rosrun moveit_commander moveit_commander_cmdline.py -h
```

### Test eigenpy

```bash
python3 -c "import eigenpy; print('eigenpy OK')"
```

---

# 🧩 Notes

* You can keep your **Python venv** active for computer vision / YOLO / Stockfish integration — this is **outside** Docker.
* Docker container handles only ROS 1.
* All ROS packages must be inside:

```
catkin_ws/src/
```

* Do **not** commit `build/`, `devel/`, or `logs/`.

---

# 🔁 Resetting the Container (if it breaks)

```bash
docker rm -f ros1-dev
```

Then recreate using the one-time setup steps.

---

# 🎯 Next Integration Milestones

* Connect Stockfish → `/square_to_pose` → `/move_piece`
* Add collision objects for pieces
* Implement atomic chess move execution
* Integrate YOLO fallback into mapping service
* Connect to WebApp → API → Pick & Place Executor

---