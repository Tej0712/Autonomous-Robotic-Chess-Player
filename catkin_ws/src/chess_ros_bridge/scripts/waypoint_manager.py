#!/usr/bin/env python3
"""
Waypoint Manager for Chess Robot
Stores and manages waypoints (joint states) for robot movements.
"""

import rospy
import json
import os
from pathlib import Path
from sensor_msgs.msg import JointState
from typing import Dict, List, Optional

def find_project_root() -> Path:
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

class WaypointManager:
    def __init__(self, config_file: Optional[str] = None):
        if config_file is None:
            workspace_root = find_project_root()
            config_file = str(workspace_root / "config" / "robot_waypoints.json")
            rospy.loginfo(f"Found project root: {workspace_root}")
            rospy.loginfo(f"Using config file: {config_file}")
        
        self.config_file = config_file
        self.waypoints: Dict[str, List[float]] = {}
        self.chess_square_waypoints: Dict[str, Dict[str, List[float]]] = {}
        
        self.joint_state_sub = rospy.Subscriber('/joint_states', JointState, self._joint_state_callback)
        self.current_joint_state = None
        
        rospy.loginfo("Waiting for joint state...")
        try:
            rospy.wait_for_message('/joint_states', JointState, timeout=5.0)
        except rospy.ROSException:
            rospy.logwarn("No joint state received. Waypoint manager will work with saved waypoints only.")
        
        self.load_waypoints()
        self.load_chess_square_waypoints()
        self._initialize_default_waypoints()
    
    def _joint_state_callback(self, msg):
        if len(msg.position) >= 6:
            self.current_joint_state = msg
    
    def _initialize_default_waypoints(self):
        """Initialize with the provided waypoints if they don't exist"""
        defaults = {
            "top_right_corner": [2.053112808858053, -1.1152404111674805, -0.5183599630938929, -2.4863163433470667, -1.4873622099505823, 0.06779474765062332],
            "top_left_corner": [1.1454160849200647, -0.649073914890625, -0.5626309553729456, -2.024551054040426, -1.5793212095843714, 0.051355939358472824],
            "bottom_right_corner": [1.6036699453936976, -0.8896942895701905, -0.07832366624941045, -2.2463680706419886, -1.5760954062091272, 0.5973213315010071],
            "bottom_left_corner": [0.6243937651263636, -0.38891442239794927, -0.24725705782045537, -1.8046542606749476, -1.5695703665362757, 0.44897472858428955],
            "board_hover": [1.510339085255758, -0.9686088722995301, -0.3574298063861292, -2.132265707055563, -1.5508230368243616, 0.30425572395324707],
            "home": [1.8686745802508753, -1.5514381688884278, -0.45022374788393194, -1.8840352497496546, -1.5315478483783167, 0.21213199198246002],
            "discard_white": [1.223668400441305, -0.6643970769694825, -0.8045666853534144, -2.1782404385008753, -1.6164329687701624, -0.06962567964662725],
            "discard_black": [2.0949648062335413, -1.111579255466797, -1.013399902974264, -2.5775214634337367, -1.6139877478228968, -0.3757408300982874]
        }
        
        for name, joints in defaults.items():
            if name not in self.waypoints:
                self.waypoints[name] = joints
                rospy.loginfo(f"Added default waypoint: {name}")
        
        self.save_waypoints()
    
    def get_current_joint_positions(self) -> Optional[List[float]]:
        """Get current joint positions in command order"""
        if self.current_joint_state is None:
            return None
        
        joint_list = list(self.current_joint_state.position[:6])
        return joint_list
    
    def save_waypoint(self, name: str, joint_angles: List[float]) -> bool:
        """Save a waypoint with given name and joint angles"""
        if len(joint_angles) != 6:
            rospy.logerr(f"Expected 6 joint angles, got {len(joint_angles)}")
            return False
        
        self.waypoints[name] = joint_angles
        self.save_waypoints()
        rospy.loginfo(f"Saved waypoint '{name}': {joint_angles}")
        return True
    
    def save_current_as_waypoint(self, name: str) -> bool:
        """Save current joint state as a waypoint"""
        current = self.get_current_joint_positions()
        if current is None:
            rospy.logerr("Could not get current joint positions")
            return False
        
        return self.save_waypoint(name, current)
    
    def get_waypoint(self, name: str) -> Optional[List[float]]:
        """Get waypoint by name"""
        return self.waypoints.get(name)
    
    def list_waypoints(self) -> List[str]:
        """List all waypoint names"""
        return list(self.waypoints.keys())
    
    def delete_waypoint(self, name: str) -> bool:
        """Delete a waypoint"""
        if name in self.waypoints:
            del self.waypoints[name]
            self.save_waypoints()
            rospy.loginfo(f"Deleted waypoint '{name}'")
            return True
        return False
    
    def load_waypoints(self):
        """Load waypoints from config file"""
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    self.waypoints = json.load(f)
                rospy.loginfo(f"Loaded {len(self.waypoints)} waypoints from {self.config_file}")
            except Exception as e:
                rospy.logwarn(f"Failed to load waypoints: {e}")
                self.waypoints = {}
        else:
            rospy.loginfo(f"Waypoint file not found, will create: {self.config_file}")
            self.waypoints = {}
    
    def save_waypoints(self):
        """Save waypoints to config file"""
        try:
            os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
            with open(self.config_file, 'w') as f:
                json.dump(self.waypoints, f, indent=2)
            rospy.loginfo(f"Saved {len(self.waypoints)} waypoints to {self.config_file}")
        except Exception as e:
            rospy.logerr(f"Failed to save waypoints: {e}")
    
    def load_chess_square_waypoints(self):
        """Load chess square waypoints from config file"""
        workspace_root = find_project_root()
        chess_square_file = str(workspace_root / "config" / "chess_square_waypoints.json")
        
        if os.path.exists(chess_square_file):
            try:
                with open(chess_square_file, 'r') as f:
                    self.chess_square_waypoints = json.load(f)
                rospy.loginfo(f"Loaded {len(self.chess_square_waypoints)} chess square waypoints from {chess_square_file}")
            except Exception as e:
                rospy.logwarn(f"Failed to load chess square waypoints: {e}")
                self.chess_square_waypoints = {}
        else:
            rospy.loginfo(f"Chess square waypoint file not found: {chess_square_file}")
            self.chess_square_waypoints = {}
    
    def save_chess_square_waypoints(self):
        """Save chess square waypoints to config file"""
        workspace_root = find_project_root()
        chess_square_file = str(workspace_root / "config" / "chess_square_waypoints.json")
        
        try:
            os.makedirs(os.path.dirname(chess_square_file), exist_ok=True)
            with open(chess_square_file, 'w') as f:
                json.dump(self.chess_square_waypoints, f, indent=2)
            rospy.loginfo(f"Saved {len(self.chess_square_waypoints)} chess square waypoints to {chess_square_file}")
        except Exception as e:
            rospy.logerr(f"Failed to save chess square waypoints: {e}")
    
    def get_square_waypoint(self, square: str, position_type: str = "drop") -> Optional[List[float]]:
        """
        Get waypoint for a chess square.
        
        Args:
            square: Chess square notation (e.g., "e4", "a1")
            position_type: "drop" or "hover" (default: "drop")
        
        Returns:
            List of 6 joint angles, or None if not found
        """
        square_lower = square.lower().strip()
        if square_lower not in self.chess_square_waypoints:
            rospy.logwarn(f"Square '{square}' not found in chess square waypoints")
            return None
        
        square_data = self.chess_square_waypoints[square_lower]
        if position_type not in square_data:
            rospy.logwarn(f"Position type '{position_type}' not found for square '{square}'")
            return None
        
        return square_data[position_type]
    
    def save_square_waypoint(self, square: str, drop_joints: List[float], hover_joints: List[float]) -> bool:
        """
        Save waypoints for a chess square.
        
        Args:
            square: Chess square notation (e.g., "e4", "a1")
            drop_joints: Joint angles for drop position (6 values)
            hover_joints: Joint angles for hover position (6 values)
        
        Returns:
            True if successful, False otherwise
        """
        if len(drop_joints) != 6 or len(hover_joints) != 6:
            rospy.logerr(f"Expected 6 joint angles for both drop and hover positions")
            return False
        
        square_lower = square.lower().strip()
        self.chess_square_waypoints[square_lower] = {
            "drop": drop_joints,
            "hover": hover_joints
        }
        
        self.save_chess_square_waypoints()
        rospy.loginfo(f"Saved waypoints for square '{square_lower}'")
        return True
    
    def save_current_as_square_waypoint(self, square: str, position_type: str) -> bool:
        """
        Save current joint state as a chess square waypoint.
        
        Args:
            square: Chess square notation (e.g., "e4", "a1")
            position_type: "drop" or "hover"
        
        Returns:
            True if successful, False otherwise
        """
        current = self.get_current_joint_positions()
        if current is None:
            rospy.logerr("Could not get current joint positions")
            return False
        
        square_lower = square.lower().strip()
        if square_lower not in self.chess_square_waypoints:
            self.chess_square_waypoints[square_lower] = {}
        
        self.chess_square_waypoints[square_lower][position_type] = current
        self.save_chess_square_waypoints()
        rospy.loginfo(f"Saved current position as '{square_lower}' {position_type}")
        return True
    
    def list_chess_squares(self) -> List[str]:
        """List all chess squares with saved waypoints"""
        return list(self.chess_square_waypoints.keys())
    
    def has_square_waypoint(self, square: str, position_type: str = "drop") -> bool:
        """Check if a square waypoint exists"""
        square_lower = square.lower().strip()
        if square_lower not in self.chess_square_waypoints:
            return False
        return position_type in self.chess_square_waypoints[square_lower]

if __name__ == '__main__':
    rospy.init_node('waypoint_manager', anonymous=True)
    manager = WaypointManager()
    rospy.spin()

