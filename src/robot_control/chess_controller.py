#!/usr/bin/env python3
"""
Chess Robot Controller
Integrates all robot control components for chess playing
"""

import logging
import time
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path

# Optional ROS import
try:
    import rospy
    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False
    rospy = None

# Import our components
from .ur10e.robot_controller import RobotController
from .planning.waypoint import Waypoint
from .kinematics.joint_vector import JointVector
from .types import Vec3, ChessSquare, ChessMove

logger = logging.getLogger(__name__)

class ChessRobotController:
    """
    Main controller for chess robot operations.
    Integrates UR10e control, movement planning, and chess-specific operations.
    """
    
    def __init__(self, 
                 simulation_mode: bool = True,
                 robot_ip: str = "192.168.1.100"):
        """
        Initialize the chess robot controller.
        
        Args:
            simulation_mode: Whether running in simulation
            robot_ip: Robot IP address for real robot
        """
        self.simulation_mode = simulation_mode
        self.robot_ip = robot_ip
        
        # Initialize robot controller
        self.robot_controller = RobotController(
            simulation_mode=simulation_mode,
            robot_ip=robot_ip,
            is_gripper_up=True
        )
        
        # Chess board dimensions (in meters)
        self.board_size = 0.4  # 40cm x 40cm
        self.square_size = self.board_size / 8  # 5cm per square
        
        # Robot workspace bounds
        self.workspace_bounds = {
            'x_min': -0.3, 'x_max': 0.3,
            'y_min': -0.3, 'y_max': 0.3,
            'z_min': 0.1, 'z_max': 0.4
        }
        
        # Predefined waypoints for chess operations
        self.waypoints = self._setup_waypoints()
        
        logger.info(f"Chess Robot Controller initialized - Simulation: {simulation_mode}")
    
    def _setup_waypoints(self) -> Dict[str, Waypoint]:
        """Setup predefined waypoints for chess operations"""
        waypoints = {}
        
        # Home position
        waypoints['home'] = Waypoint(
            label='home',
            pos=(0.0, 0.0, 0.3),
            jv=JointVector(0.0, -1.57, 1.57, 0.0, 1.57, 0.0)
        )
        
        # Above board center
        waypoints['board_center'] = Waypoint(
            label='board_center',
            pos=(0.0, 0.0, 0.15),
            jv=JointVector(0.0, -1.2, 1.2, 0.0, 1.2, 0.0)
        )
        
        # Above each square (a1 to h8)
        for row in range(8):
            for col in range(8):
                square = chr(ord('a') + col) + str(8 - row)
                x = (col - 3.5) * self.square_size
                y = (row - 3.5) * self.square_size
                z = 0.1  # Above the square
                
                waypoints[square] = Waypoint(
                    label=square,
                    pos=(x, y, z),
                    jv=self._calculate_joint_angles(x, y, z)
                )
        
        return waypoints
    
    def _calculate_joint_angles(self, x: float, y: float, z: float) -> JointVector:
        """
        Calculate joint angles for a given position.
        This is a simplified version - in practice you'd use proper IK.
        """
        # Simplified calculation - in practice use proper inverse kinematics
        shoulder_pan = 0.0
        shoulder_lift = -1.2
        elbow = 1.2
        wrist_1 = 0.0
        wrist_2 = 1.2
        wrist_3 = 0.0
        
        return JointVector(shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3)
    
    def move_to_square(self, square: str) -> bool:
        """
        Move robot to a specific chess square.
        
        Args:
            square: Chess square notation (e.g., 'e4')
            
        Returns:
            True if successful, False otherwise
        """
        if square not in self.waypoints:
            logger.error(f"Unknown square: {square}")
            return False
        
        waypoint = self.waypoints[square]
        joint_angles = waypoint.jv.as_list()
        
        logger.info(f"Moving to square {square}")
        return self.robot_controller.command_robot(joint_angles, duration=2.0)
    
    def move_to_home(self) -> bool:
        """Move robot to home position"""
        return self.move_to_square('home')
    
    def move_to_board_center(self) -> bool:
        """Move robot to board center position"""
        return self.move_to_square('board_center')
    
    def pick_up_piece(self, square: str) -> bool:
        """
        Pick up a piece from a specific square.
        
        Args:
            square: Chess square notation (e.g., 'e4')
            
        Returns:
            True if successful, False otherwise
        """
        logger.info(f"Picking up piece from {square}")
        
        # Move to square
        if not self.move_to_square(square):
            return False
        
        # Lower to piece
        waypoint = self.waypoints[square]
        x, y, z = waypoint.pos
        lower_pos = (x, y, z - 0.02)  # Lower by 2cm
        
        # Calculate joint angles for lower position
        joint_angles = self._calculate_joint_angles(x, y, z - 0.02)
        
        if not self.robot_controller.command_robot(joint_angles.as_list(), duration=1.0):
            return False
        
        # Close gripper
        if not self.robot_controller.close_gripper():
            return False
        
        time.sleep(0.5)  # Wait for gripper to close
        
        # Lift piece
        if not self.move_to_square(square):
            return False
        
        logger.info(f"Piece picked up from {square}")
        return True
    
    def place_piece(self, square: str) -> bool:
        """
        Place a piece on a specific square.
        
        Args:
            square: Chess square notation (e.g., 'e4')
            
        Returns:
            True if successful, False otherwise
        """
        logger.info(f"Placing piece on {square}")
        
        # Move to square
        if not self.move_to_square(square):
            return False
        
        # Lower to board
        waypoint = self.waypoints[square]
        x, y, z = waypoint.pos
        lower_pos = (x, y, z - 0.02)  # Lower by 2cm
        
        # Calculate joint angles for lower position
        joint_angles = self._calculate_joint_angles(x, y, z - 0.02)
        
        if not self.robot_controller.command_robot(joint_angles.as_list(), duration=1.0):
            return False
        
        # Open gripper
        if not self.robot_controller.open_gripper():
            return False
        
        time.sleep(0.5)  # Wait for gripper to open
        
        # Lift up
        if not self.move_to_square(square):
            return False
        
        logger.info(f"Piece placed on {square}")
        return True
    
    def execute_move(self, move: ChessMove) -> bool:
        """
        Execute a chess move.
        
        Args:
            move: Tuple of (from_square, to_square)
            
        Returns:
            True if successful, False otherwise
        """
        from_square, to_square = move
        
        logger.info(f"Executing move: {from_square} -> {to_square}")
        
        # Pick up piece from source square
        if not self.pick_up_piece(from_square):
            logger.error(f"Failed to pick up piece from {from_square}")
            return False
        
        # Place piece on destination square
        if not self.place_piece(to_square):
            logger.error(f"Failed to place piece on {to_square}")
            return False
        
        logger.info(f"Move executed successfully: {from_square} -> {to_square}")
        return True
    
    def calibrate_board(self) -> bool:
        """
        Calibrate the robot's understanding of the chess board.
        This would typically involve moving to known positions and recording them.
        """
        logger.info("Calibrating chess board...")
        
        # Move to home position
        if not self.move_to_home():
            return False
        
        # Move to board center
        if not self.move_to_board_center():
            return False
        
        # Test a few key squares
        test_squares = ['a1', 'e4', 'h8']
        for square in test_squares:
            if not self.move_to_square(square):
                logger.warning(f"Failed to reach {square}")
                return False
        
        logger.info("Board calibration completed")
        return True
    
    def is_ready(self) -> bool:
        """Check if the robot is ready for operations"""
        return self.robot_controller.is_robot_ready()
    
    def emergency_stop(self):
        """Emergency stop the robot"""
        self.robot_controller.emergency_stop()
        logger.warning("Emergency stop activated")
    
    def cleanup(self):
        """Cleanup resources"""
        self.robot_controller.cleanup()
        logger.info("Chess Robot Controller cleaned up")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.cleanup()
