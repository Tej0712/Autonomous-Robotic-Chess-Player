"""
Waypoint System for Chess Robot

Defines waypoint system for chess board positions, including home positions,
board squares, and special waypoints for captured pieces and safety positions.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional
import logging

@dataclass
class Waypoint:
    """Represents a waypoint with position and joint configuration."""
    label: str
    position: np.ndarray  # [x, y, z] in meters
    joint_angles: np.ndarray  # [6] joint angles for UR10e
    gripper_open: bool = True

class WaypointSystem:
    """
    Manages waypoints for chess robot operations.
    
    Provides predefined waypoints for chess board squares, home positions,
    captured piece storage areas, and special positions for different move types.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.waypoints: Dict[str, Waypoint] = {}
        self._setup_waypoints()
    
    def _setup_waypoints(self):
        """Initialize all waypoints for chess operations."""
        
        # Board configuration (in meters) - matches chess_scene.xml
        board_origin = np.array([0.2, 0.2, 0.1])  # Bottom-left corner (a1)
        square_size = 0.05  # 5cm per square
        hover_height = 0.08  # Height above board for safety
        drop_height = 0.005  # Height for placing pieces
        
        # Home position
        home_joint_angles = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])
        home_position = self._forward_kinematics(home_joint_angles)
        
        self.waypoints["home"] = Waypoint(
            label="home",
            position=home_position,
            joint_angles=home_joint_angles,
            gripper_open=True
        )
        
        # Observe position
        observe_joint_angles = np.array([0.2, -1.2, 1.0, -1.3, -1.57, 0.0])
        observe_position = self._forward_kinematics(observe_joint_angles)
        
        self.waypoints["observe"] = Waypoint(
            label="observe", 
            position=observe_position,
            joint_angles=observe_joint_angles,
            gripper_open=True
        )
        
        # Captured piece storage areas
        white_captured_pos = np.array([0.6, 0.2, 0.15])
        black_captured_pos = np.array([0.6, 0.4, 0.15])
        
        self.waypoints["white_captured"] = Waypoint(
            label="white_captured",
            position=white_captured_pos,
            joint_angles=self._inverse_kinematics(white_captured_pos),
            gripper_open=True
        )
        
        self.waypoints["black_captured"] = Waypoint(
            label="black_captured", 
            position=black_captured_pos,
            joint_angles=self._inverse_kinematics(black_captured_pos),
            gripper_open=True
        )
        
        # Generate chess board waypoints
        files = "abcdefgh"
        for file_idx, file in enumerate(files):
            for rank in range(1, 9):
                square = f"{file}{rank}"
                
                # Calculate square position
                x = board_origin[0] + file_idx * square_size
                y = board_origin[1] + (rank - 1) * square_size
                z = board_origin[2]
                
                square_pos = np.array([x, y, z])
                square_joint_angles = self._inverse_kinematics(square_pos)
                
                # Square waypoint
                self.waypoints[square] = Waypoint(
                    label=square,
                    position=square_pos,
                    joint_angles=square_joint_angles,
                    gripper_open=True
                )
                
                # Hover waypoint
                hover_pos = square_pos + np.array([0, 0, hover_height])
                hover_joint_angles = self._inverse_kinematics(hover_pos)
                
                self.waypoints[f"{square}_hover"] = Waypoint(
                    label=f"{square}_hover",
                    position=hover_pos,
                    joint_angles=hover_joint_angles,
                    gripper_open=True
                )
                
                # Drop waypoint
                drop_pos = square_pos + np.array([0, 0, drop_height])
                drop_joint_angles = self._inverse_kinematics(drop_pos)
                
                self.waypoints[f"{square}_drop"] = Waypoint(
                    label=f"{square}_drop",
                    position=drop_pos,
                    joint_angles=drop_joint_angles,
                    gripper_open=False
                )
        
        self.logger.info(f"Initialized {len(self.waypoints)} waypoints")
    
    def get_waypoint(self, label: str) -> Optional[Waypoint]:
        """Get a waypoint by label."""
        return self.waypoints.get(label)
    
    def get_square_waypoints(self, square: str) -> Dict[str, Waypoint]:
        """Get all waypoints for a chess square."""
        return {
            'square': self.waypoints.get(square),
            'hover': self.waypoints.get(f"{square}_hover"),
            'drop': self.waypoints.get(f"{square}_drop")
        }
    
    def get_captured_storage(self, piece_color: str) -> Waypoint:
        """Get storage waypoint for captured pieces."""
        storage_key = f"{piece_color}_captured"
        return self.waypoints.get(storage_key, self.waypoints["white_captured"])
    
    def _forward_kinematics(self, joint_angles: np.ndarray) -> np.ndarray:
        """
        Forward kinematics for UR10e robot.
        Calculates end effector position from joint angles.
        """
        base_x = 0.0
        base_y = 0.0  
        base_z = 0.118
        
        x = base_x + 0.3 * np.cos(joint_angles[0]) * np.cos(joint_angles[1])
        y = base_y + 0.3 * np.sin(joint_angles[0]) * np.cos(joint_angles[1])
        z = base_z + 0.3 * np.sin(joint_angles[1]) + 0.1
        
        return np.array([x, y, z])
    
    def _inverse_kinematics(self, target_position: np.ndarray) -> np.ndarray:
        """
        Inverse kinematics for UR10e robot.
        Calculates joint angles from target end effector position.
        """
        x, y, z = target_position
        
        base_angle = np.arctan2(y, x)
        reach = np.sqrt(x**2 + y**2)
        
        joint_angles = np.array([
            base_angle,  # Base rotation
            -1.2,        # Shoulder
            1.0,         # Elbow  
            -1.3,        # Wrist 1
            -1.57,       # Wrist 2
            0.0          # Wrist 3
        ])
        
        return joint_angles
    
    def validate_waypoint(self, waypoint: Waypoint) -> bool:
        """Validate that a waypoint is within safe limits."""
        joint_limits = np.array([
            [-2*np.pi, 2*np.pi],    # Base
            [-np.pi, np.pi],        # Shoulder
            [-np.pi, np.pi],        # Elbow
            [-2*np.pi, 2*np.pi],    # Wrist 1
            [-2*np.pi, 2*np.pi],    # Wrist 2
            [-2*np.pi, 2*np.pi]     # Wrist 3
        ])
        
        for i, angle in enumerate(waypoint.joint_angles):
            if angle < joint_limits[i, 0] or angle > joint_limits[i, 1]:
                self.logger.warning(f"Joint {i} angle {angle} out of limits")
                return False
        
        workspace_limits = {
            'x': (0.2, 0.9),
            'y': (0.0, 0.8), 
            'z': (0.05, 0.5)
        }
        
        pos = waypoint.position
        if (pos[0] < workspace_limits['x'][0] or pos[0] > workspace_limits['x'][1] or
            pos[1] < workspace_limits['y'][0] or pos[1] > workspace_limits['y'][1] or
            pos[2] < workspace_limits['z'][0] or pos[2] > workspace_limits['z'][1]):
            self.logger.warning(f"Position {pos} outside workspace limits")
            return False
        
        return True
    
    def get_all_waypoints(self) -> Dict[str, Waypoint]:
        """Get all waypoints."""
        return self.waypoints.copy()
    
    def print_waypoints(self):
        """Print all waypoints for debugging."""
        print("\n=== Waypoint System ===")
        for label, waypoint in self.waypoints.items():
            print(f"{label}: pos={waypoint.position}, joints={waypoint.joint_angles}")
        print("=======================\n")
