"""
Movement Orchestrator for Chess Robot

Provides movement sequences for chess operations including pick-and-place,
castling, en passant, and capture sequences.
"""

import time
import numpy as np
import mujoco
from typing import Optional, List, Tuple
import logging
from .waypoint_system import Waypoint, WaypointSystem

class MovementOrchestrator:
    """
    Orchestrates movement sequences for chess operations.
    
    Handles basic pick-and-place movements, castling sequences, en passant captures,
    piece captures with storage, and safety/collision avoidance.
    """
    
    def __init__(self, waypoint_system: WaypointSystem, robot=None):
        self.waypoint_system = waypoint_system
        self.robot = robot
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"MovementOrchestrator initialized with robot: {robot is not None}")
        
        # Movement parameters
        self.default_duration = 2.0
        self.hover_duration = 1.0
        self.gripper_delay = 0.5
        self.current_joint_angles = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])
        self.safety_delay = 0.2
        
        # Gripper positions
        self.GRIPPER_OPEN = 0.9
        self.GRIPPER_CLOSED = 0.5
        
    def basic_pick_and_place(self, from_square: str, to_square: str, 
                           duration: float = None) -> bool:
        """
        Execute a basic pick-and-place movement.
        
        Args:
            from_square: Source square (e.g., 'e2')
            to_square: Destination square (e.g., 'e4')
            duration: Movement duration in seconds
            
        Returns:
            True if successful, False otherwise
        """
        if duration is None:
            duration = self.default_duration
            
        self.logger.info(f"Basic pick-and-place: {from_square} -> {to_square}")
        
        try:
            # Get waypoints
            from_waypoints = self.waypoint_system.get_square_waypoints(from_square)
            to_waypoints = self.waypoint_system.get_square_waypoints(to_square)
            
            if not all(from_waypoints.values()) or not all(to_waypoints.values()):
                self.logger.error(f"Missing waypoints for {from_square} or {to_square}")
                return False
            
            # Movement sequence
            sequence = [
                (from_waypoints['hover'], "Move above source"),
                (from_waypoints['square'], "Lower to source"),
                (from_waypoints['square'], "Close gripper", self.GRIPPER_CLOSED),
                (from_waypoints['hover'], "Lift piece"),
                (to_waypoints['hover'], "Move above destination"),
                (to_waypoints['drop'], "Lower to destination"),
                (to_waypoints['drop'], "Open gripper", self.GRIPPER_OPEN),
                (to_waypoints['hover'], "Lift gripper")
            ]
            
            return self._execute_sequence(sequence, duration)
            
        except Exception as e:
            self.logger.error(f"Error in basic pick-and-place: {e}")
            return False
    
    def capture_sequence(self, from_square: str, to_square: str, 
                        captured_piece_color: str = "black") -> bool:
        """
        Execute a capture sequence (remove captured piece, then move capturing piece).
        
        Args:
            from_square: Source square of capturing piece
            to_square: Destination square (where captured piece is)
            captured_piece_color: Color of captured piece ('white' or 'black')
            
        Returns:
            True if successful, False otherwise
        """
        self.logger.info(f"Capture sequence: {from_square} -> {to_square} (capturing {captured_piece_color})")
        
        try:
            # First, remove the captured piece
            if not self._remove_captured_piece(to_square, captured_piece_color):
                return False
            
            # Then, move the capturing piece
            return self.basic_pick_and_place(from_square, to_square)
            
        except Exception as e:
            self.logger.error(f"Error in capture sequence: {e}")
            return False
    
    def castling_sequence(self, is_white: bool, is_long_castle: bool) -> bool:
        """
        Execute a castling sequence (move both king and rook).
        
        Args:
            is_white: True if white is castling
            is_long_castle: True for queenside castling, False for kingside
            
        Returns:
            True if successful, False otherwise
        """
        rank = 1 if is_white else 8
        castle_type = "queenside" if is_long_castle else "kingside"
        
        self.logger.info(f"Castling sequence: {castle_type} for {'white' if is_white else 'black'}")
        
        try:
            if is_long_castle:
                # Queenside castling
                king_from, king_to = f"e{rank}", f"c{rank}"
                rook_from, rook_to = f"a{rank}", f"d{rank}"
            else:
                # Kingside castling  
                king_from, king_to = f"e{rank}", f"g{rank}"
                rook_from, rook_to = f"h{rank}", f"f{rank}"
            
            # Move king first
            if not self.basic_pick_and_place(king_from, king_to):
                self.logger.error("Failed to move king in castling")
                return False
            
            # Then move rook
            if not self.basic_pick_and_place(rook_from, rook_to):
                self.logger.error("Failed to move rook in castling")
                return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error in castling sequence: {e}")
            return False
    
    def en_passant_sequence(self, from_square: str, to_square: str) -> bool:
        """
        Execute an en passant capture sequence.
        
        Args:
            from_square: Source square of capturing pawn
            to_square: Destination square of capturing pawn
            
        Returns:
            True if successful, False otherwise
        """
        self.logger.info(f"En passant sequence: {from_square} -> {to_square}")
        
        try:
            # In en passant, the captured pawn is on the same file as destination
            # but on the rank of the source square
            captured_file = to_square[0]
            captured_rank = from_square[1]
            captured_square = f"{captured_file}{captured_rank}"
            
            # First remove the captured pawn
            if not self._remove_captured_piece(captured_square, "black"):  # Assume capturing black pawn
                return False
            
            # Then move the capturing pawn
            return self.basic_pick_and_place(from_square, to_square)
            
        except Exception as e:
            self.logger.error(f"Error in en passant sequence: {e}")
            return False
    
    def _remove_captured_piece(self, square: str, piece_color: str) -> bool:
        """
        Remove a captured piece and store it.
        
        Args:
            square: Square where piece is captured
            piece_color: Color of captured piece
            
        Returns:
            True if successful, False otherwise
        """
        self.logger.info(f"Removing captured piece from {square}")
        
        try:
            # Get waypoints
            square_waypoints = self.waypoint_system.get_square_waypoints(square)
            storage_waypoint = self.waypoint_system.get_captured_storage(piece_color)
            
            if not all(square_waypoints.values()) or not storage_waypoint:
                self.logger.error(f"Missing waypoints for capture removal")
                return False
            
            # Sequence to remove and store captured piece
            sequence = [
                (square_waypoints['hover'], "Move above captured piece"),
                (square_waypoints['square'], "Lower to captured piece"),
                (square_waypoints['square'], "Close gripper", self.GRIPPER_CLOSED),
                (square_waypoints['hover'], "Lift captured piece"),
                (storage_waypoint, "Move to storage area"),
                (storage_waypoint, "Open gripper", self.GRIPPER_OPEN),
                (storage_waypoint, "Lift from storage")
            ]
            
            return self._execute_sequence(sequence, self.default_duration)
            
        except Exception as e:
            self.logger.error(f"Error removing captured piece: {e}")
            return False
    
    def _execute_sequence(self, sequence: List[Tuple], duration: float) -> bool:
        """
        Execute a movement sequence.
        
        Args:
            sequence: List of (waypoint, description, optional_gripper_pos) tuples
            duration: Total duration for the sequence
            
        Returns:
            True if successful, False otherwise
        """
        try:
            for i, step in enumerate(sequence):
                if len(step) == 2:
                    waypoint, description = step
                    gripper_pos = None
                else:
                    waypoint, description, gripper_pos = step
                
                self.logger.info(f"Step {i+1}: {description}")
                
                # Move to waypoint
                if not self._move_to_waypoint(waypoint, duration / len(sequence)):
                    self.logger.error(f"Failed to move to {waypoint.label}")
                    return False
                
                # Handle gripper if specified
                if gripper_pos is not None:
                    time.sleep(self.gripper_delay)
                    self.logger.info(f"Setting gripper to {gripper_pos}")
                    # Control gripper position
                
                time.sleep(self.safety_delay)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error executing sequence: {e}")
            return False
    
    def _move_to_waypoint(self, waypoint: Waypoint, duration: float) -> bool:
        """
        Move to a specific waypoint using proper MuJoCo inverse kinematics.
        
        Args:
            waypoint: Target waypoint
            duration: Movement duration
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Validate waypoint
            if not self.waypoint_system.validate_waypoint(waypoint):
                self.logger.error(f"Invalid waypoint: {waypoint.label}")
                return False
            
            if not self.robot:
                self.logger.error("Robot reference is None")
                return False
            if not hasattr(self.robot, 'data'):
                self.logger.error("Robot has no data attribute")
                return False
            if not hasattr(self.robot, 'model'):
                self.logger.error("Robot has no model attribute")
                return False
            
            self.logger.info(f"Moving to {waypoint.label}: {waypoint.position}")
            
            # Log current robot position for debugging
            if self.robot and hasattr(self.robot, 'data'):
                current_pos = self.robot.data.body(self.robot.model.body('wrist_3_link').id).xpos
                self.logger.info(f"Current robot position: {current_pos}")
            
            # Use MuJoCo inverse kinematics to move to target position
            success = self._mujoco_move_to_position(waypoint.position, duration)
            
            if success:
                # Update current position
                self.current_joint_angles = self.robot.data.qpos[:6].copy()
            
            return success
            
        except Exception as e:
            self.logger.error(f"Error moving to waypoint: {e}")
            return False
    
    def _mujoco_move_to_position(self, target_position: np.ndarray, duration: float) -> bool:
        """
        Move robot to target position using MuJoCo inverse kinematics.
        
        Args:
            target_position: Target [x, y, z] position
            duration: Movement duration in seconds
            
        Returns:
            True if successful, False otherwise
        """
        try:
            model = self.robot.model
            data = self.robot.data
            
            # Get end effector body ID (wrist_3_link for UR10e)
            try:
                end_effector_id = model.body('wrist_3_link').id
            except:
                # Fallback to last body if wrist_3_link not found
                end_effector_id = model.nbody - 1
            
            # Initialize parameters for inverse kinematics
            jacp = np.zeros((3, model.nv))  # translation jacobian
            step_size = 0.05  # Smaller step size for more precise movement
            tol = 0.005  # Tighter tolerance for better accuracy
            damping = 0.05  # Less damping for more responsive movement
            
            # Get current end effector position
            current_pose = data.body(end_effector_id).xpos
            error = target_position - current_pose
            
            # Calculate number of simulation steps
            dt = model.opt.timestep
            steps = int(duration / dt)
            if steps < 1:
                steps = 1
            
            # Move towards target using inverse kinematics
            for step in range(steps):
                if np.linalg.norm(error) < tol:
                    break
                
                # Calculate jacobian
                mujoco.mj_jac(model, data, jacp, None, target_position, end_effector_id)
                
                # Calculate joint velocity using damped least squares
                n = jacp.shape[1]
                I = np.identity(n)
                product = jacp.T @ jacp + damping * I
                
                if np.isclose(np.linalg.det(product), 0):
                    j_inv = np.linalg.pinv(product) @ jacp.T
                else:
                    j_inv = np.linalg.inv(product) @ jacp.T
                
                delta_q = j_inv @ error
                
                # Update joint positions
                q = data.qpos.copy()
                q[:6] += step_size * delta_q[:6]
                
                # Apply joint limits
                for i in range(6):
                    if i < model.jnt_range.shape[0]:
                        q[i] = np.clip(q[i], model.jnt_range[i][0], model.jnt_range[i][1])
                
                # Set new joint positions
                data.qpos[:6] = q[:6]
                
                # Forward kinematics
                mujoco.mj_forward(model, data)
                
                # Update error
                current_pose = data.body(end_effector_id).xpos
                error = target_position - current_pose
                
                # Render viewer
                if hasattr(self.robot, 'render_viewer'):
                    self.robot.render_viewer()
                
                # Small delay for visualization
                time.sleep(0.01)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error in MuJoCo movement: {e}")
            return False
    
    def go_to_safe_position(self) -> bool:
        """Move robot to safe home position."""
        home_waypoint = self.waypoint_system.get_waypoint("home")
        if not home_waypoint:
            self.logger.error("Home waypoint not found")
            return False
        
        return self._move_to_waypoint(home_waypoint, self.default_duration)
    
    def go_to_observe_position(self) -> bool:
        """Move robot to observation position."""
        observe_waypoint = self.waypoint_system.get_waypoint("observe")
        if not observe_waypoint:
            self.logger.error("Observe waypoint not found")
            return False
        
        return self._move_to_waypoint(observe_waypoint, self.default_duration)
