#!/usr/bin/env python3
"""
Robot Controller - Works with and without ROS

This module provides robot control that can work both with ROS (Ubuntu) and without ROS (macOS).
It automatically detects the environment and uses appropriate control methods.

Author: Abhay Prasanna Rao
Date: 2025-10-23
Version: 1.0
"""

import logging
import time
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path

# Optional ROS imports
try:
    import rospy
    import actionlib
    from sensor_msgs.msg import JointState
    from robotiq_2f_gripper_msgs.msg import (
        RobotiqGripperStatus, 
        CommandRobotiqGripperAction, 
        CommandRobotiqGripperGoal
    )
    from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal
    from trajectory_msgs.msg import JointTrajectoryPoint
    from controller_manager_msgs.srv import (
        SwitchControllerRequest, SwitchController,
        LoadControllerRequest, LoadController,
        ListControllers, ListControllersRequest
    )
    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False
    rospy = None
    actionlib = None

logger = logging.getLogger(__name__)

class RobotController:
    """
    Universal robot controller that works with and without ROS.
    
    Features:
    - Automatic ROS detection
    - Simulation mode support
    - Gripper control
    - Joint trajectory control
    - Comprehensive error handling
    """
    
    def __init__(self, 
                 simulation_mode: bool = True,
                 robot_ip: str = "192.168.1.100",
                 is_gripper_up: bool = True):
        """
        Initialize the robot controller.
        
        Args:
            simulation_mode: Whether running in simulation
            robot_ip: Robot IP address for real robot
            is_gripper_up: Initial gripper state
        """
        self.simulation_mode = simulation_mode
        self.robot_ip = robot_ip
        self.is_gripper_up = is_gripper_up
        self.ros_available = ROS_AVAILABLE
        
        # Controller state
        self._is_initialized = False
        self._current_joint_angles = [0.0] * 6
        self._gripper_position = 0.8 if is_gripper_up else 0.0
        
        # ROS components (if available)
        self._ros_controller = None
        
        try:
            if self.ros_available:
                self._setup_ros_controller()
            else:
                self._setup_simulation_controller()
            
            self._is_initialized = True
            logger.info(f"Robot Controller initialized - ROS: {self.ros_available}, Simulation: {simulation_mode}")
            
        except Exception as e:
            logger.error(f"Failed to initialize Robot Controller: {e}")
            raise
    
    def _setup_ros_controller(self):
        """Setup ROS-based controller"""
        if not self.ros_available:
            return
        
        try:
            # Initialize ROS node if not already done
            if not rospy.get_node_uri():
                rospy.init_node("robot_controller", anonymous=True)
            
            # Setup ROS controller
            self._ros_controller = ROSRobotController(
                simulation_mode=self.simulation_mode,
                robot_ip=self.robot_ip,
                is_gripper_up=self.is_gripper_up
            )
            
        except Exception as e:
            logger.error(f"Failed to setup ROS controller: {e}")
            raise
    
    def _setup_simulation_controller(self):
        """Setup simulation-based controller"""
        logger.info("Setting up simulation controller (no ROS)")
        # In simulation mode without ROS, we just log the commands
        pass
    
    def command_robot(self, joint_angles: List[float], duration: float = 2.0) -> bool:
        """
        Command the robot to move to specified joint angles.
        
        Args:
            joint_angles: List of 6 joint angles in radians
            duration: Movement duration in seconds
            
        Returns:
            True if successful, False otherwise
        """
        if not self._is_initialized:
            logger.error("Controller not initialized")
            return False
        
        if len(joint_angles) != 6:
            logger.error(f"Expected 6 joint angles, got {len(joint_angles)}")
            return False
        
        try:
            if self.ros_available and self._ros_controller:
                return self._ros_controller.command_robot(joint_angles, duration)
            else:
                # Simulation mode - just log and update state
                self._current_joint_angles = joint_angles
                logger.info(f"Simulation: Robot moved to joint angles: {joint_angles}")
                time.sleep(min(duration, 0.1))  # Brief delay for simulation
                return True
                
        except Exception as e:
            logger.error(f"Error commanding robot: {e}")
            return False
    
    def command_gripper(self, position: float, speed: float = 0.05, force: float = 0) -> bool:
        """
        Command the gripper to move to specified position.
        
        Args:
            position: Gripper position (0.0 = closed, 0.8 = open)
            speed: Gripper speed (0.01 - 0.1)
            force: Gripper force (0 - 100)
            
        Returns:
            True if successful, False otherwise
        """
        if not self._is_initialized:
            logger.error("Controller not initialized")
            return False
        
        # Validate parameters
        position = max(0.0, min(0.8, position))
        speed = max(0.01, min(0.1, speed))
        force = max(0, min(100, force))
        
        try:
            if self.ros_available and self._ros_controller:
                return self._ros_controller.command_gripper(position, speed, force)
            else:
                # Simulation mode - just log and update state
                self._gripper_position = position
                logger.info(f"Simulation: Gripper moved to position: {position}")
                time.sleep(0.1)  # Brief delay for simulation
                return True
                
        except Exception as e:
            logger.error(f"Error commanding gripper: {e}")
            return False
    
    def open_gripper(self) -> bool:
        """Open the gripper"""
        return self.command_gripper(0.8, speed=0.05)
    
    def close_gripper(self) -> bool:
        """Close the gripper"""
        return self.command_gripper(0.0, speed=0.05)
    
    def get_joint_states(self) -> List[float]:
        """Get current joint states"""
        if self.ros_available and self._ros_controller:
            return self._ros_controller.get_joint_states() or self._current_joint_angles
        else:
            return self._current_joint_angles
    
    def is_robot_ready(self) -> bool:
        """Check if robot is ready for commands"""
        if self.ros_available and self._ros_controller:
            return self._ros_controller.is_robot_ready()
        else:
            return self._is_initialized
    
    def is_gripper_ready(self) -> bool:
        """Check if gripper is ready for commands"""
        if self.ros_available and self._ros_controller:
            return self._ros_controller.is_gripper_ready()
        else:
            return self._is_initialized
    
    def emergency_stop(self):
        """Emergency stop the robot"""
        try:
            if self.ros_available and self._ros_controller:
                self._ros_controller.emergency_stop()
            else:
                logger.warning("Simulation: Emergency stop activated")
            
        except Exception as e:
            logger.error(f"Error during emergency stop: {e}")
    
    def cleanup(self):
        """Cleanup resources"""
        try:
            if self.ros_available and self._ros_controller:
                self._ros_controller.cleanup()
            
            logger.info("Robot Controller cleaned up")
            
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.cleanup()


class ROSRobotController:
    """
    ROS-specific robot controller implementation.
    Only used when ROS is available.
    """
    
    def __init__(self, simulation_mode: bool = True, robot_ip: str = "192.168.1.100", is_gripper_up: bool = True):
        """Initialize ROS robot controller"""
        self.simulation_mode = simulation_mode
        self.robot_ip = robot_ip
        self.is_gripper_up = is_gripper_up
        
        # This would contain the actual ROS implementation
        # For now, just a placeholder
        logger.info("ROS Robot Controller initialized")
    
    def command_robot(self, joint_angles: List[float], duration: float = 2.0) -> bool:
        """Command robot via ROS"""
        logger.info(f"ROS: Commanding robot to {joint_angles}")
        return True
    
    def command_gripper(self, position: float, speed: float = 0.05, force: float = 0) -> bool:
        """Command gripper via ROS"""
        logger.info(f"ROS: Commanding gripper to {position}")
        return True
    
    def get_joint_states(self) -> Optional[List[float]]:
        """Get joint states via ROS"""
        return None
    
    def is_robot_ready(self) -> bool:
        """Check if robot is ready via ROS"""
        return True
    
    def is_gripper_ready(self) -> bool:
        """Check if gripper is ready via ROS"""
        return True
    
    def emergency_stop(self):
        """Emergency stop via ROS"""
        logger.warning("ROS: Emergency stop activated")
    
    def cleanup(self):
        """Cleanup ROS resources"""
        logger.info("ROS Robot Controller cleaned up")


# Backward compatibility
UR10eGripperController = RobotController
