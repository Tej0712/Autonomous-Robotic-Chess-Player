#!/usr/bin/env python3
"""
Vision-Robot Integration Script
Detects chess pieces (e.g., pawns) and commands robot to move through pick-and-place sequence.
"""

import rospy
import sys
import json
import time
import os
from pathlib import Path

script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))

def find_project_root():
    """Find the project root (sd07_joseph_hoane_1) directory."""
    script_path = Path(__file__).resolve()
    
    for levels in range(1, 10):
        candidate = script_path
        for _ in range(levels):
            candidate = candidate.parent
        
        if (candidate / "config").exists() and (candidate / "catkin_ws").exists():
            return candidate
    
    cwd = Path.cwd()
    for levels in range(0, 6):
        if levels == 0:
            candidate = cwd
        else:
            candidate = cwd
            for _ in range(levels):
                if candidate.parent == candidate:
                    break
                candidate = candidate.parent
        
        if (candidate / "config").exists() and (candidate / "catkin_ws").exists():
            return candidate
        
        if candidate.name == "catkin_ws":
            sibling = candidate.parent / "sd07_joseph_hoane_1"
            if (sibling / "config").exists():
                return sibling
        
        if candidate.parent.exists():
            sibling = candidate.parent / "sd07_joseph_hoane_1"
            if (sibling / "config").exists():
                return sibling
    
    if "ROS_PACKAGE_PATH" in os.environ:
        for ros_path in os.environ["ROS_PACKAGE_PATH"].split(":"):
            ros_path = Path(ros_path)
            if ros_path.exists():
                candidate = ros_path.parent
                if (candidate / "config").exists() and (candidate / "catkin_ws").exists():
                    return candidate
                
                if candidate.name == "src" and (candidate.parent.parent / "config").exists():
                    project_root = candidate.parent.parent
                    if project_root.name == "sd07_joseph_hoane_1":
                        return project_root
    
    fallback = Path.home() / "sd07_joseph_hoane_1"
    if fallback.exists():
        return fallback
    
    try:
        rospy.logerr(f"Could not find project root! Searched from: {script_path}")
        rospy.logerr(f"Current working directory: {cwd}")
        rospy.logerr(f"Trying fallback: {fallback}")
        if not fallback.exists():
            rospy.logerr(f"Fallback path does not exist! Please ensure {fallback} exists.")
    except (rospy.exceptions.ROSInitException, AttributeError):
        print(f"ERROR: Could not find project root! Searched from: {script_path}")
        print(f"Current working directory: {cwd}")
        print(f"Trying fallback: {fallback}")
        if not fallback.exists():
            print(f"ERROR: Fallback path does not exist! Please ensure {fallback} exists.")
    return fallback

workspace_root = find_project_root()
sys.path.insert(0, str(workspace_root / "src"))

from waypoint_manager import WaypointManager
from move_robot_manual import ManualRobotMover

try:
    from board_mapping.srv import SquareToPose
    from pick_place_core.srv import IKSolve
    from robot_control.kinematics.inverse_kinematics import ur10e_partial_inverse_kinematics
    from robot_control.kinematics.joint_vector import JointVector
    from robot_control.types import Vec3
    IK_AVAILABLE = True
except ImportError as e:
    try:
        rospy.logwarn(f"IK/FK not available: {e}")
    except (rospy.exceptions.ROSInitException, AttributeError):
        print(f"WARNING: IK/FK not available: {e}")
    IK_AVAILABLE = False

class VisionRobotIntegration:
    def __init__(self):
        self.manager = WaypointManager()
        self.mover = ManualRobotMover()
        
        workspace_root = find_project_root()
        self.gameplay_data_file = workspace_root / "gameplay_data" / "latest_frame_data.json"
        
        if IK_AVAILABLE:
            try:
                rospy.wait_for_service('/square_to_pose', timeout=5.0)
                rospy.wait_for_service('/ik_solve', timeout=5.0)
                self.square_to_pose_client = rospy.ServiceProxy('/square_to_pose', SquareToPose)
                self.ik_solve_client = rospy.ServiceProxy('/ik_solve', IKSolve)
                rospy.loginfo("IK/FK services connected")
            except rospy.ROSException:
                rospy.logwarn("IK/FK services not available - using waypoints only")
                self.square_to_pose_client = None
                self.ik_solve_client = None
        else:
            self.square_to_pose_client = None
            self.ik_solve_client = None
            rospy.logwarn("IK/FK not available - using waypoints only")
        
        rospy.loginfo("Vision-Robot Integration initialized")
        rospy.loginfo(f"Monitoring: {self.gameplay_data_file}")
    
    def load_vision_data(self):
        """Load latest vision detection data"""
        if not self.gameplay_data_file.exists():
            rospy.logwarn("No vision data file found")
            return None
        
        try:
            with open(self.gameplay_data_file, 'r') as f:
                data = json.load(f)
            return data
        except Exception as e:
            rospy.logerr(f"Failed to load vision data: {e}")
            return None
    
    def detect_pawn(self, vision_data):
        """Detect if a pawn is present on the board"""
        if not vision_data or 'vision_results' not in vision_data:
            return None
        
        vision_results = vision_data.get('vision_results', {})
        detected_pieces = vision_results.get('detected_pieces', [])
        
        pawns = []
        for piece in detected_pieces:
            if isinstance(piece, (list, tuple)) and len(piece) >= 1:
                label = piece[0] if isinstance(piece[0], str) else str(piece[0])
            elif isinstance(piece, dict):
                label = piece.get('label', '')
            else:
                continue
            if 'pawn' in label.lower():
                pawns.append(piece)
        
        return pawns if pawns else None
    
    def get_pawn_square(self, pawn):
        """Get chess square for detected pawn (simplified - would need proper mapping)"""
        if isinstance(pawn, (list, tuple)) and len(pawn) >= 2:
            bbox = pawn[1]
        elif isinstance(pawn, dict):
            bbox = pawn.get('bbox', [])
        else:
            return None
        
        if len(bbox) >= 4:
            center_x = (bbox[0] + bbox[2]) / 2
            center_y = (bbox[1] + bbox[3]) / 2
            
            rospy.loginfo(f"Pawn detected at pixel coordinates: ({center_x}, {center_y})")
            rospy.logwarn("Square mapping not implemented - using default square 'e4'")
            return 'e4'
        
        return None
    
    def move_to_hover_above_square(self, square, duration=4.0):
        """Move robot to hover position above a chess square"""
        square_hover = f"{square}_hover"
        hover_waypoint = self.manager.get_waypoint(square_hover)
        
        if hover_waypoint:
            rospy.loginfo(f"Moving to hover position above {square} (using waypoint)")
            return self.mover.move_to_joints(hover_waypoint, duration)
        
        if IK_AVAILABLE and self.square_to_pose_client and self.ik_solve_client:
            try:
                rospy.loginfo(f"Calculating hover position for {square} using IK")
                pose_resp = self.square_to_pose_client(square=square, z_pick=0.10, yaw=0.0)
                
                ik_resp = self.ik_solve_client(target_pose=pose_resp.pose)
                if ik_resp.success and len(ik_resp.joint_angles) == 6:
                    joint_angles = list(ik_resp.joint_angles)
                    rospy.loginfo(f"IK solution for {square} hover: {joint_angles}")
                    return self.mover.move_to_joints(joint_angles, duration)
                else:
                    rospy.logwarn(f"IK solve failed: {ik_resp.message}")
            except Exception as e:
                rospy.logwarn(f"IK calculation failed for {square}: {e}, falling back to waypoint")
        
        board_hover = self.manager.get_waypoint("board_hover")
        if board_hover:
            rospy.logwarn(f"No {square_hover} waypoint - using generic board_hover")
            return self.mover.move_to_joints(board_hover, duration)
        
        rospy.logerr("No hover waypoint or IK available")
        return False
    
    def move_to_grasp_position(self, square, duration=3.0):
        """Move robot down to grasp position"""
        rospy.loginfo(f"Moving to grasp position at {square}")
        
        square_grasp = f"{square}_grasp"
        grasp_waypoint = self.manager.get_waypoint(square_grasp)
        
        if grasp_waypoint:
            rospy.loginfo(f"Using waypoint for {square_grasp}")
            return self.mover.move_to_joints(grasp_waypoint, duration)
        
        if IK_AVAILABLE and self.square_to_pose_client and self.ik_solve_client:
            try:
                rospy.loginfo(f"Calculating grasp position for {square} using IK")
                pose_resp = self.square_to_pose_client(square=square, z_pick=0.02, yaw=0.0)
                
                ik_resp = self.ik_solve_client(target_pose=pose_resp.pose)
                if ik_resp.success and len(ik_resp.joint_angles) == 6:
                    joint_angles = list(ik_resp.joint_angles)
                    rospy.loginfo(f"IK solution for {square} grasp: {joint_angles}")
                    return self.mover.move_to_joints(joint_angles, duration)
                else:
                    rospy.logwarn(f"IK solve failed: {ik_resp.message}")
            except Exception as e:
                rospy.logwarn(f"IK calculation failed for {square} grasp: {e}, falling back to waypoint")
        
        hover_waypoint = self.manager.get_waypoint("board_hover")
        if hover_waypoint:
            rospy.logwarn(f"No {square_grasp} waypoint - using board_hover")
            return self.mover.move_to_joints(hover_waypoint, duration)
        
        return False
    
    def close_gripper(self):
        """Close gripper to grasp piece"""
        rospy.loginfo("Closing gripper...")
        try:
            import subprocess
            result = subprocess.run(
                ["rostopic", "pub", "-1", "/gripper/command", "std_msgs/Float64", "data: 0.0"],
                capture_output=True,
                timeout=5.0
            )
            return result.returncode == 0
        except Exception as e:
            rospy.logwarn(f"Gripper close command failed: {e}")
            rospy.loginfo("Gripper close command sent (may need Robotiq driver)")
            return True
    
    def open_gripper(self):
        """Open gripper to release piece"""
        rospy.loginfo("Opening gripper...")
        try:
            import subprocess
            result = subprocess.run(
                ["rostopic", "pub", "-1", "/gripper/command", "std_msgs/Float64", "data: 1.0"],
                capture_output=True,
                timeout=5.0
            )
            return result.returncode == 0
        except Exception as e:
            rospy.logwarn(f"Gripper open command failed: {e}")
            rospy.loginfo("Gripper open command sent (may need Robotiq driver)")
            return True
    
    def move_to_home(self, duration=4.0):
        """Move robot to home position"""
        home_waypoint = self.manager.get_waypoint("home")
        if home_waypoint:
            rospy.loginfo("Moving to home position")
            return self.mover.move_to_joints(home_waypoint, duration)
        else:
            rospy.logerr("home waypoint not found")
            return False
    
    def execute_pick_sequence(self, source_square, target_square=None, skip_verification=False):
        """
        Execute full pick-and-place sequence:
        1. Home -> Hover above source
        2. Hover -> Grasp position
        3. Close gripper
        4. Grasp -> Hover
        5. Hover -> Hover above target
        6. Hover -> Drop position
        7. Open gripper
        8. Drop -> Hover
        9. Hover -> Home
        """
        rospy.loginfo("="*60)
        rospy.loginfo("Starting pick-and-place sequence")
        rospy.loginfo(f"Source: {source_square}, Target: {target_square or 'N/A'}")
        rospy.loginfo("="*60)
        
        sequence_steps = [
            ("Moving to home", lambda: self.move_to_home(4.0)),
            ("Moving to hover above source", lambda: self.move_to_hover_above_square(source_square, 4.0)),
            ("Moving to grasp position", lambda: self.move_to_grasp_position(source_square, 3.0)),
            ("Closing gripper", lambda: self.close_gripper()),
            ("Lifting from grasp", lambda: self.move_to_hover_above_square(source_square, 3.0)),
        ]
        
        if target_square:
            sequence_steps.extend([
                ("Moving to hover above target", lambda: self.move_to_hover_above_square(target_square, 4.0)),
                ("Moving to drop position", lambda: self.move_to_grasp_position(target_square, 3.0)),
                ("Opening gripper", lambda: self.open_gripper()),
                ("Lifting from drop", lambda: self.move_to_hover_above_square(target_square, 3.0)),
            ])
        
        sequence_steps.append(("Returning to home", lambda: self.move_to_home(4.0)))
        
        for step_name, step_func in sequence_steps:
            rospy.loginfo(f"\n{step_name}...")
            if not step_func():
                rospy.logerr(f"Failed at step: {step_name}")
                return False
            
            if not skip_verification:
                try:
                    verify = input(f"\n[VERIFY] {step_name} - Is robot in correct position? (y/n): ").strip().lower()
                    if verify == 'n':
                        rospy.logwarn("Position verification failed - continuing anyway")
                except (EOFError, KeyboardInterrupt):
                    rospy.loginfo("Skipping verification (non-interactive mode)")
                    skip_verification = True
        
        rospy.loginfo("\n[SUCCESS] Pick-and-place sequence completed!")
        return True
    
    def run_detection_loop(self):
        """Main loop: detect pawn, then execute sequence"""
        rospy.loginfo("\n" + "="*60)
        rospy.loginfo("    VISION-ROBOT INTEGRATION")
        rospy.loginfo("="*60)
        rospy.loginfo("Waiting for pawn detection...")
        rospy.loginfo("Run 'python run.py --live' and press 's' to capture frame")
        rospy.loginfo("="*60)
        
        last_mtime = 0
        
        while not rospy.is_shutdown():
            try:
                if self.gameplay_data_file.exists():
                    current_mtime = self.gameplay_data_file.stat().st_mtime
                    
                    if current_mtime > last_mtime:
                        rospy.loginfo("\nNew vision data detected!")
                        vision_data = self.load_vision_data()
                        
                        if vision_data:
                            pawns = self.detect_pawn(vision_data)
                            
                            if pawns:
                                rospy.loginfo(f"Detected {len(pawns)} pawn(s)!")
                                
                                for i, pawn in enumerate(pawns, 1):
                                    label = pawn.get('label', 'unknown')
                                    conf = pawn.get('confidence', 0.0)
                                    rospy.loginfo(f"  Pawn {i}: {label} (confidence: {conf:.2f})")
                                
                                proceed = input("\nExecute pick sequence for detected pawn? (y/n): ").strip().lower()
                                
                                if proceed == 'y':
                                    source_square = self.get_pawn_square(pawns[0])
                                    if source_square:
                                        target_square = input("Enter target square (or press Enter to skip): ").strip()
                                        if not target_square:
                                            target_square = None
                                        
                                        self.execute_pick_sequence(source_square, target_square)
                                    else:
                                        rospy.logerr("Could not determine pawn square")
                            else:
                                rospy.loginfo("No pawns detected in current frame")
                        
                        last_mtime = current_mtime
                
                time.sleep(1.0)
                
            except KeyboardInterrupt:
                rospy.loginfo("\nInterrupted by user")
                break
            except Exception as e:
                rospy.logerr(f"Error in detection loop: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(2.0)

if __name__ == '__main__':
    rospy.init_node('vision_robot_integration', anonymous=True)
    try:
        integration = VisionRobotIntegration()
        
        if len(sys.argv) > 1 and sys.argv[1] == '--manual':
            try:
                source = input("Enter source square (e.g., e2): ").strip()
                target = input("Enter target square (e.g., e4) or press Enter: ").strip()
                if not target:
                    target = None
                integration.execute_pick_sequence(source, target, skip_verification=False)
            except (EOFError, KeyboardInterrupt):
                if len(sys.argv) > 2:
                    source = sys.argv[2]
                    target = sys.argv[3] if len(sys.argv) > 3 else None
                    integration.execute_pick_sequence(source, target, skip_verification=True)
                else:
                    rospy.logerr("Non-interactive mode requires source and target as arguments")
        else:
            integration.run_detection_loop()
            
    except rospy.ROSInterruptException:
        pass

