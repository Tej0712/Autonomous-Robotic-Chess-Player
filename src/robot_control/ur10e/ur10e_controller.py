#!/usr/bin/env python3
"""
Enhanced UR10e Robot Controller
Provides comprehensive robot control for chess operations
"""

import sys
import rospy
import actionlib
import subprocess
import roslaunch
import rosnode
import time
import logging
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path

# ROS imports
from sensor_msgs.msg import JointState
from robotiq_2f_gripper_msgs.msg import (
    RobotiqGripperStatus, 
    CommandRobotiqGripperFeedback,
    CommandRobotiqGripperResult, 
    CommandRobotiqGripperAction, 
    CommandRobotiqGripperGoal
)
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal
from trajectory_msgs.msg import JointTrajectoryPoint
from controller_manager_msgs.srv import SwitchControllerRequest, SwitchController
from controller_manager_msgs.srv import LoadControllerRequest, LoadController
from controller_manager_msgs.srv import ListControllers, ListControllersRequest
from cartesian_control_msgs.msg import (
    FollowCartesianTrajectoryAction,
    FollowCartesianTrajectoryGoal,
    CartesianTrajectoryPoint,
)

logger = logging.getLogger(__name__)

class EnhancedUR10eController:
    """
    Enhanced UR10e robot controller that integrates with the current chess robot system.
    Combines robust robot control with modern chess system architecture.
    """
    
    # Controller configurations
    JOINT_TRAJECTORY_CONTROLLERS = [
        "scaled_pos_joint_traj_controller",
        "scaled_vel_joint_traj_controller", 
        "pos_joint_traj_controller",
        "vel_joint_traj_controller",
        "forward_joint_traj_controller",
    ]
    
    CARTESIAN_TRAJECTORY_CONTROLLERS = [
        "pose_based_cartesian_traj_controller",
        "joint_based_cartesian_traj_controller",
        "forward_cartesian_traj_controller",
    ]
    
    CONFLICTING_CONTROLLERS = ["joint_group_vel_controller", "twist_controller"]
    
    # Joint names
    JOINT_NAMES_UR10E = [
        "elbow_joint",
        "shoulder_lift_joint", 
        "shoulder_pan_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    ]
    
    JOINT_NAMES_GRIPPER = ["finger_joint"]
    
    def __init__(self, 
                 is_gripper_up: bool = True,
                 simulation_mode: bool = False,
                 robot_ip: str = "192.168.1.100"):
        """
        Initialize the enhanced UR10e controller.
        
        Args:
            is_gripper_up: Initial gripper state
            simulation_mode: Whether running in simulation
            robot_ip: Robot IP address for real robot
        """
        self.simulation_mode = simulation_mode
        self.robot_ip = robot_ip
        self.is_gripper_up = is_gripper_up
        self._timeout = rospy.Duration(5)
        
        # Initialize ROS node
        if not rospy.get_node_uri():
            rospy.init_node("enhanced_ur10e_controller", anonymous=True)
        
        # Controller setup
        self._setup_controllers()
        
        # Gripper setup
        self._setup_gripper()
        
        # Action clients
        self._setup_action_clients()
        
        logger.info(f"Enhanced UR10e Controller initialized - Simulation: {simulation_mode}")
    
    def _setup_controllers(self):
        """Setup robot controllers"""
        self._switch_srv = rospy.ServiceProxy(
            "controller_manager/switch_controller", SwitchController
        )
        self._load_srv = rospy.ServiceProxy("controller_manager/load_controller", LoadController)
        self._list_srv = rospy.ServiceProxy("controller_manager/list_controllers", ListControllers)
        
        try:
            self._switch_srv.wait_for_service(self._timeout.to_sec())
        except rospy.exceptions.ROSException as err:
            logger.error(f"Could not reach controller switch service: {err}")
            sys.exit(-1)
        
        # Switch to joint trajectory controller
        self._switch_controller(self.JOINT_TRAJECTORY_CONTROLLERS[0])
    
    def _setup_gripper(self):
        """Setup gripper control"""
        self._gripper_status = self.is_gripper_up
        
        # Prepare launcher UUID for restart
        self._uuid = roslaunch.rlutil.get_or_generate_uuid(None, False)
        
        # Gripper action client
        self._gripper_client = actionlib.SimpleActionClient(
            "robotiq_2f_gripper_control/command_robotiq_action",
            CommandRobotiqGripperAction
        )
        
        # Wait for gripper action server
        if not self._gripper_client.wait_for_server(timeout=rospy.Duration(5)):
            logger.warning("Gripper action server not available")
    
    def _setup_action_clients(self):
        """Setup action clients for robot control"""
        # Joint trajectory action client
        self._joint_traj_client = actionlib.SimpleActionClient(
            "scaled_pos_joint_traj_controller/follow_joint_trajectory",
            FollowJointTrajectoryAction
        )
        
        # Cartesian trajectory action client
        self._cartesian_traj_client = actionlib.SimpleActionClient(
            "pose_based_cartesian_traj_controller/follow_cartesian_trajectory",
            FollowCartesianTrajectoryAction
        )
        
        # Wait for action servers
        self._joint_traj_client.wait_for_server(timeout=rospy.Duration(5))
        self._cartesian_traj_client.wait_for_server(timeout=rospy.Duration(5))
    
    def _switch_controller(self, target_controller: str) -> bool:
        """Switch to the target controller"""
        try:
            # Get list of running controllers
            running_controllers = self._list_srv().controller
            
            # Stop conflicting controllers
            for controller in self.CONFLICTING_CONTROLLERS:
                if controller in [c.name for c in running_controllers]:
                    stop_req = SwitchControllerRequest()
                    stop_req.start_controllers = []
                    stop_req.stop_controllers = [controller]
                    stop_req.strictness = SwitchControllerRequest.BEST_EFFORT
                    stop_req.start_asap = False
                    stop_req.timeout = self._timeout
                    self._switch_srv(stop_req)
            
            # Switch to target controller
            start_req = SwitchControllerRequest()
            start_req.start_controllers = [target_controller]
            start_req.stop_controllers = []
            start_req.strictness = SwitchControllerRequest.STRICT
            start_req.start_asap = True
            start_req.timeout = self._timeout
            result = self._switch_srv(start_req)
            
            if result.ok:
                logger.info(f"Switched to controller: {target_controller}")
                return True
            else:
                logger.error(f"Failed to switch to controller: {target_controller}")
                return False
                
        except Exception as e:
            logger.error(f"Error switching controller: {e}")
            return False
    
    def command_robot(self, joint_angles: List[float], duration: float = 2.0) -> bool:
        """
        Command the robot to move to specified joint angles.
        
        Args:
            joint_angles: List of 6 joint angles in radians
            duration: Movement duration in seconds
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if len(joint_angles) != 6:
                logger.error(f"Expected 6 joint angles, got {len(joint_angles)}")
                return False
            
            # Create trajectory goal
            goal = FollowJointTrajectoryGoal()
            goal.trajectory.joint_names = self.JOINT_NAMES_UR10E
            
            # Create trajectory point
            point = JointTrajectoryPoint()
            point.positions = joint_angles
            point.time_from_start = rospy.Duration(duration)
            goal.trajectory.points = [point]
            
            # Send goal
            self._joint_traj_client.send_goal(goal)
            
            # Wait for result
            success = self._joint_traj_client.wait_for_result(timeout=rospy.Duration(duration + 2))
            
            if success:
                logger.info(f"Robot moved to joint angles: {joint_angles}")
                return True
            else:
                logger.error("Robot movement failed")
                return False
                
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
        try:
            if not self._gripper_client.server_is_ready():
                logger.warning("Gripper action server not ready")
                return False
            
            # Create gripper goal
            goal = CommandRobotiqGripperGoal()
            goal.position = position
            goal.speed = speed
            goal.force = force
            
            # Send goal
            self._gripper_client.send_goal(goal)
            
            # Wait for result
            success = self._gripper_client.wait_for_result(timeout=rospy.Duration(5))
            
            if success:
                result = self._gripper_client.get_result()
                # Update gripper status based on result
                self._gripper_status = True  # Movement completed successfully
                logger.info(f"Gripper moved to position: {position}")
                return True
            else:
                logger.error("Gripper movement failed")
                return False
                
        except Exception as e:
            logger.error(f"Error commanding gripper: {e}")
            return False
    
    def open_gripper(self) -> bool:
        """Open the gripper"""
        return self.command_gripper(0.8, speed=0.05)
    
    def close_gripper(self) -> bool:
        """Close the gripper"""
        return self.command_gripper(0.0, speed=0.05)
    
    def turn_on_gripper_using_ros(self) -> bool:
        """Restart the gripper driver using roslaunch"""
        try:
            # Kill existing gripper nodes
            rosnode.kill_nodes(['/robotiq_2f_gripper_control'])
            time.sleep(2)
            
            # Launch gripper driver
            launch_file = Path(__file__).parent.parent.parent / "ros_workspace" / "src" / "chess_robot_ros" / "launch" / "gripper_driver.launch"
            
            if not launch_file.exists():
                logger.error(f"Gripper launch file not found: {launch_file}")
                return False
            
            # Start gripper driver
            launch = roslaunch.parent.ROSLaunchParent(
                self._uuid, 
                [str(launch_file)], 
                is_core=True
            )
            launch.start()
            
            logger.info("Gripper driver restarted")
            return True
            
        except Exception as e:
            logger.error(f"Error restarting gripper: {e}")
            return False
    
    def get_joint_states(self) -> Optional[List[float]]:
        """Get current joint states"""
        try:
            # This would typically subscribe to /joint_states topic
            # For now, return None as placeholder
            return None
        except Exception as e:
            logger.error(f"Error getting joint states: {e}")
            return None
    
    def is_robot_ready(self) -> bool:
        """Check if robot is ready for commands"""
        return (self._joint_traj_client.server_is_ready() and 
                self._gripper_client.server_is_ready())
    
    def emergency_stop(self):
        """Emergency stop the robot"""
        try:
            # Stop all trajectories
            self._joint_traj_client.cancel_all_goals()
            self._cartesian_traj_client.cancel_all_goals()
            self._gripper_client.cancel_all_goals()
            
            logger.warning("Emergency stop activated")
            
        except Exception as e:
            logger.error(f"Error during emergency stop: {e}")
    
    def cleanup(self):
        """Cleanup resources"""
        try:
            # Cancel all goals
            self._joint_traj_client.cancel_all_goals()
            self._cartesian_traj_client.cancel_all_goals()
            self._gripper_client.cancel_all_goals()
            
            logger.info("Enhanced UR10e Controller cleaned up")
            
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.cleanup()
