#!/usr/bin/env python3
"""
Simple Pick and Place Executor (No MoveIt dependency)
Uses direct robot control via FollowJointTrajectoryAction
"""

import rospy
import actionlib
import sys
import os
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger
from board_mapping.srv import SquareToPose
from pick_place_core.srv import MovePiece, MovePieceResponse
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal
from trajectory_msgs.msg import JointTrajectoryPoint
from sensor_msgs.msg import JointState
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../../../src'))
try:
    from robot_control.kinematics.inverse_kinematics import ur10e_partial_inverse_kinematics
    from robot_control.kinematics.joint_vector import JointVector
    IK_AVAILABLE = True
except ImportError as e:
    rospy.logwarn(f"Could not import IK solver: {e}. IK will not be available.")
    IK_AVAILABLE = False

class SimpleExecutor:
    """Simple executor using direct robot control"""
    
    def __init__(self):
        rospy.init_node('simple_executor')
        
        # Robot control - use correct action server path
        self.joint_traj_client = actionlib.SimpleActionClient(
            '/scaled_pos_joint_traj_controller/follow_joint_trajectory',
            FollowJointTrajectoryAction
        )
        
        # Gripper control
        self.gripper_open = rospy.ServiceProxy('/gripper/open', Trigger)
        self.gripper_close = rospy.ServiceProxy('/gripper/close', Trigger)
        
        # Board mapping
        self.square_to_pose = rospy.ServiceProxy('/square_to_pose', SquareToPose)
        
        # Current joint state
        self.current_joint_state = None
        self.joint_state_sub = rospy.Subscriber('/joint_states', JointState, self._joint_state_callback)
        
        # Wait for services
        rospy.loginfo("Waiting for services...")
        self.joint_traj_client.wait_for_server(timeout=rospy.Duration(10))
        rospy.wait_for_service('/gripper/open', timeout=5)
        rospy.wait_for_service('/gripper/close', timeout=5)
        rospy.wait_for_service('/square_to_pose', timeout=5)
        
        # Wait for initial joint state
        rospy.loginfo("Waiting for joint state...")
        rospy.wait_for_message('/joint_states', JointState, timeout=5.0)
        
        rospy.loginfo("Simple executor ready!")
    
    def _joint_state_callback(self, msg):
        """Callback to store current joint state"""
        if len(msg.position) >= 6:
            self.current_joint_state = msg
    
    def move_piece(self, req):
        """Execute pick and place operation"""
        try:
            rospy.loginfo(f"Moving from {req.from_square} to {req.to_square}")
            
            # Get poses from board mapping
            source_pose = self.square_to_pose(
                square=req.from_square, 
                z_pick=req.z_pick, 
                yaw=req.yaw
            ).pose
            target_pose = self.square_to_pose(
                square=req.to_square, 
                z_pick=req.z_place, 
                yaw=req.yaw
            ).pose
            
            # Execute pick and place sequence
            success = self._execute_pick_place(source_pose, target_pose)
            
            if success:
                return MovePieceResponse(success=True, message="Move completed successfully")
            else:
                return MovePieceResponse(success=False, message="Move failed")
                
        except Exception as e:
            rospy.logerr(f"Move failed: {e}")
            return MovePieceResponse(success=False, message=str(e))
    
    def _execute_pick_place(self, source_pose, target_pose):
        """Execute the pick and place sequence"""
        try:
            # Step 1: Move above source
            rospy.loginfo("Moving above source...")
            above_source = self._pose_above(source_pose, 0.1)
            if not self._move_to_pose(above_source):
                return False
            
            # Step 2: Lower to source
            rospy.loginfo("Lowering to source...")
            if not self._move_to_pose(source_pose):
                return False
            
            # Step 3: Close gripper
            rospy.loginfo("Closing gripper...")
            self.gripper_close()
            rospy.sleep(1.0)
            
            # Step 4: Lift up
            rospy.loginfo("Lifting up...")
            if not self._move_to_pose(above_source):
                return False
            
            # Step 5: Move above target
            rospy.loginfo("Moving above target...")
            above_target = self._pose_above(target_pose, 0.1)
            if not self._move_to_pose(above_target):
                return False
            
            # Step 6: Lower to target
            rospy.loginfo("Lowering to target...")
            if not self._move_to_pose(target_pose):
                return False
            
            # Step 7: Open gripper
            rospy.loginfo("Opening gripper...")
            self.gripper_open()
            rospy.sleep(1.0)
            
            # Step 8: Lift back up
            rospy.loginfo("Lifting back up...")
            if not self._move_to_pose(above_target):
                return False
            
            rospy.loginfo("Pick and place completed!")
            return True
            
        except Exception as e:
            rospy.logerr(f"Pick and place failed: {e}")
            return False
    
    def _pose_above(self, pose, height_offset):
        """Create pose above given pose"""
        above = PoseStamped()
        above.header = pose.header
        above.pose = pose.pose
        above.pose.position.z += height_offset
        return above
    
    def _move_to_pose(self, pose):
        """Move robot to given pose using IK"""
        try:
            joint_angles = self._pose_to_joints(pose)
            
            if joint_angles is None:
                rospy.logerr("Failed to solve IK")
                return False
            
            return self._move_to_joints(joint_angles)
            
        except Exception as e:
            rospy.logerr(f"Failed to move to pose: {e}")
            import traceback
            rospy.logerr(traceback.format_exc())
            return False
    
    def _pose_to_joints(self, pose):
        """Convert pose to joint angles using IK"""
        if not IK_AVAILABLE:
            rospy.logerr("IK solver not available")
            return None
        
        try:
            target_pos = (
                pose.pose.position.x,
                pose.pose.position.y,
                pose.pose.position.z
            )
            
            initial_guess = None
            if self.current_joint_state is not None:
                joint_list = list(self.current_joint_state.position[:6])
                joint_vector = JointVector.from_topic(joint_list)
                initial_guess = joint_vector
            
            joint_vector = ur10e_partial_inverse_kinematics(
                target_pos,
                initial_q_hat=initial_guess
            )
            
            joint_angles_command = joint_vector.as_command()
            rospy.loginfo(f"IK solved: {joint_angles_command}")
            return joint_angles_command
            
        except Exception as e:
            rospy.logerr(f"IK solve failed: {e}")
            import traceback
            rospy.logerr(traceback.format_exc())
            return None
    
    def _move_to_joints(self, joint_angles, duration=4.0):
        """Move robot to joint angles
        
        Args:
            joint_angles: List of 6 joint angles in command order:
                [elbow, shoulder_lift, shoulder_pan, wrist_1, wrist_2, wrist_3]
        """
        try:
            goal = FollowJointTrajectoryGoal()
            goal.trajectory.joint_names = [
                'elbow_joint',
                'shoulder_lift_joint',
                'shoulder_pan_joint',
                'wrist_1_joint',
                'wrist_2_joint',
                'wrist_3_joint'
            ]
            
            if len(joint_angles) != 6:
                rospy.logerr(f"Expected 6 joint angles, got {len(joint_angles)}")
                return False
            
            point = JointTrajectoryPoint()
            point.positions = joint_angles
            point.time_from_start = rospy.Duration(duration)
            goal.trajectory.points = [point]
            
            rospy.loginfo(f"Sending joint trajectory: {joint_angles}")
            self.joint_traj_client.send_goal(goal)
            success = self.joint_traj_client.wait_for_result(timeout=rospy.Duration(duration + 2.0))
            
            if success:
                state = self.joint_traj_client.get_state()
                if state == actionlib.GoalStatus.SUCCEEDED:
                    rospy.loginfo("Motion completed successfully")
                    return True
                else:
                    rospy.logwarn(f"Motion completed with state: {state}")
                    return True
            else:
                rospy.logerr("Motion timed out")
                return False
            
        except Exception as e:
            rospy.logerr(f"Failed to move to joints: {e}")
            import traceback
            rospy.logerr(traceback.format_exc())
            return False

def main():
    executor = SimpleExecutor()
    
    # Create service
    service = rospy.Service('/move_piece', MovePiece, executor.move_piece)
    rospy.loginfo("Simple executor service ready")
    
    rospy.spin()

if __name__ == '__main__':
    main()
