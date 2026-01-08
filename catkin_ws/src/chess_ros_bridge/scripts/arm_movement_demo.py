#!/usr/bin/env python3
"""
Arm Movement Demo using IK, FK, and Waypoints
Moves the UR10e arm in basic directions: up, down, left, right
Uses forward kinematics to get current pose, then inverse kinematics to plan movements
"""

import rospy
import sys
import os
import actionlib
import math
import numpy as np
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped, Quaternion
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal
from trajectory_msgs.msg import JointTrajectoryPoint
from pick_place_core.srv import IKSolve

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../../src'))

from robot_control.kinematics.forward_kinematics import ur10e_forward_kinematics
from robot_control.kinematics.joint_vector import JointVector
from robot_control.planning.waypoint import Waypoint
from robot_control.types import Vec3

class ArmMovementDemo:
    """Demo for moving the arm using IK, FK, and waypoints"""
    
    def __init__(self):
        rospy.init_node('arm_movement_demo', anonymous=True)
        
        self.current_joint_positions = None
        self.current_ee_pose = None
        self.joint_names = [
            'shoulder_pan_joint',
            'shoulder_lift_joint',
            'elbow_joint',
            'wrist_1_joint',
            'wrist_2_joint',
            'wrist_3_joint'
        ]
        
        self.traj_controller_joint_order = [
            'elbow_joint',
            'shoulder_lift_joint',
            'shoulder_pan_joint',
            'wrist_1_joint',
            'wrist_2_joint',
            'wrist_3_joint'
        ]
        
        self.joint_sub = rospy.Subscriber('/joint_states', JointState, self.joint_state_callback)
        self.joint_traj_client = actionlib.SimpleActionClient(
            '/scaled_pos_joint_traj_controller/follow_joint_trajectory',
            FollowJointTrajectoryAction
        )
        
        rospy.loginfo("Waiting for IK solver service...")
        rospy.wait_for_service('/ik_solve', timeout=10)
        self.ik_client = rospy.ServiceProxy('/ik_solve', IKSolve)
        
        rospy.loginfo("Waiting for joint trajectory action server...")
        self.joint_traj_client.wait_for_server(timeout=rospy.Duration(10))
        
        rospy.loginfo("Waiting for current joint positions...")
        timeout = rospy.Time.now() + rospy.Duration(5.0)
        while self.current_joint_positions is None and rospy.Time.now() < timeout:
            rospy.sleep(0.1)
        
        if self.current_joint_positions is None:
            rospy.logerr("Failed to get current joint positions. Is the robot connected?")
            sys.exit(1)
        
        rospy.loginfo("Arm movement demo ready!")
        rospy.loginfo(f"Current joint positions: {self.current_joint_positions}")
    
    def joint_state_callback(self, msg):
        """Callback to get current joint positions and update FK"""
        try:
            if len(msg.position) >= 6:
                joint_list = list(msg.position[:6])
                self.current_joint_positions = joint_list
                
                joint_vector = JointVector.from_topic(joint_list)
                self._update_current_pose(joint_vector)
        except Exception as e:
            rospy.logwarn(f"Error processing joint states: {e}")
    
    def _update_current_pose(self, joint_vector):
        """Update current end-effector pose using forward kinematics"""
        try:
            fk_positions = ur10e_forward_kinematics(joint_vector.as_np())
            ee_position = fk_positions[-1]
            
            self.current_ee_pose = {
                'position': ee_position,
                'joint_vector': joint_vector
            }
        except Exception as e:
            rospy.logwarn(f"Error computing FK: {e}")
    
    def _get_current_pose_stamped(self, frame_id='base_link'):
        """Get current end-effector pose as PoseStamped using FK"""
        if self.current_ee_pose is None:
            if self.current_joint_positions is None:
                return None
            joint_vector = JointVector.from_topic(self.current_joint_positions)
            self._update_current_pose(joint_vector)
        
        if self.current_ee_pose is None:
            return None
        
        pose = PoseStamped()
        pose.header.frame_id = frame_id
        pose.header.stamp = rospy.Time.now()
        
        ee_pos = self.current_ee_pose['position']
        pose.pose.position.x = float(ee_pos[0])
        pose.pose.position.y = float(ee_pos[1])
        pose.pose.position.z = float(ee_pos[2])
        
        qx, qy, qz, qw = self._quaternion_from_euler(math.pi, 0.0, 0.0)
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        
        return pose
    
    def _quaternion_from_euler(self, roll, pitch, yaw):
        """Convert Euler angles to quaternion"""
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)
        
        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy
        
        return qx, qy, qz, qw
    
    def _solve_ik(self, target_pose):
        """Solve inverse kinematics for target pose"""
        try:
            ik_req = IKSolve.Request()
            ik_req.target_pose = target_pose
            
            ik_resp = self.ik_client(ik_req)
            
            if not ik_resp.success:
                rospy.logerr(f"IK solve failed: {ik_resp.message}")
                return None
            
            return ik_resp.joint_angles
            
        except Exception as e:
            rospy.logerr(f"Error solving IK: {e}")
            return None
    
    def _create_waypoint(self, label, position, joint_angles):
        """Create a waypoint from position and joint angles"""
        joint_vector = JointVector.from_list(joint_angles[:6])
        return Waypoint(
            label=label,
            position=position,
            joint_angles=joint_vector
        )
    
    def _execute_trajectory(self, waypoints, duration_per_point=2.0):
        """Execute trajectory through waypoints"""
        if not waypoints:
            rospy.logerr("No waypoints provided")
            return False
        
        try:
            goal = FollowJointTrajectoryGoal()
            goal.trajectory.joint_names = self.traj_controller_joint_order
            
            total_time = 0.0
            for i, waypoint in enumerate(waypoints):
                joint_angles = waypoint.get_joint_list()
                point = JointTrajectoryPoint()
                point.positions = joint_angles
                point.time_from_start = rospy.Duration(total_time)
                goal.trajectory.points.append(point)
                
                total_time += duration_per_point
            
            self.joint_traj_client.send_goal(goal)
            success = self.joint_traj_client.wait_for_result(
                timeout=rospy.Duration(total_time + 2.0)
            )
            
            if success and self.joint_traj_client.get_state() == actionlib.GoalStatus.SUCCEEDED:
                rospy.loginfo("Trajectory executed successfully")
                if waypoints:
                    self.current_joint_positions = waypoints[-1].get_joint_list()
                return True
            else:
                rospy.logwarn("Trajectory execution may not have completed successfully")
                return False
                
        except Exception as e:
            rospy.logerr(f"Failed to execute trajectory: {e}")
            return False
    
    def move_to_pose(self, target_pose, use_waypoints=True):
        """Move to target pose using IK and waypoints"""
        current_pose = self._get_current_pose_stamped()
        if current_pose is None:
            rospy.logerr("Could not get current pose")
            return False
        
        target_joint_angles = self._solve_ik(target_pose)
        if target_joint_angles is None:
            return False
        
        if use_waypoints:
            waypoint = self._create_waypoint("target", 
                                          (target_pose.pose.position.x,
                                           target_pose.pose.position.y,
                                           target_pose.pose.position.z),
                                          target_joint_angles)
            return self._execute_trajectory([waypoint])
        else:
            return self._move_to_joints_direct(target_joint_angles)
    
    def _move_to_joints_direct(self, joint_angles, duration=2.0):
        """Move robot directly to joint angles"""
        try:
            goal = FollowJointTrajectoryGoal()
            goal.trajectory.joint_names = self.traj_controller_joint_order
            
            point = JointTrajectoryPoint()
            point.positions = joint_angles
            point.time_from_start = rospy.Duration(duration)
            goal.trajectory.points = [point]
            
            self.joint_traj_client.send_goal(goal)
            success = self.joint_traj_client.wait_for_result(
                timeout=rospy.Duration(duration + 2.0)
            )
            
            if success and self.joint_traj_client.get_state() == actionlib.GoalStatus.SUCCEEDED:
                self.current_joint_positions = joint_angles
                return True
            return False
                
        except Exception as e:
            rospy.logerr(f"Failed to move to joints: {e}")
            return False
    
    def move_up(self, distance=0.05):
        """Move arm up in cartesian space"""
        current_pose = self._get_current_pose_stamped()
        if current_pose is None:
            rospy.logerr("Could not get current pose")
            return False
        
        target_pose = PoseStamped()
        target_pose.header = current_pose.header
        target_pose.pose = current_pose.pose
        target_pose.pose.position.z += distance
        
        rospy.loginfo(f"Moving UP by {distance:.3f}m (z: {current_pose.pose.position.z:.3f} -> {target_pose.pose.position.z:.3f})")
        return self.move_to_pose(target_pose)
    
    def move_down(self, distance=0.05):
        """Move arm down in cartesian space"""
        current_pose = self._get_current_pose_stamped()
        if current_pose is None:
            rospy.logerr("Could not get current pose")
            return False
        
        target_pose = PoseStamped()
        target_pose.header = current_pose.header
        target_pose.pose = current_pose.pose
        target_pose.pose.position.z -= distance
        
        rospy.loginfo(f"Moving DOWN by {distance:.3f}m (z: {current_pose.pose.position.z:.3f} -> {target_pose.pose.position.z:.3f})")
        return self.move_to_pose(target_pose)
    
    def move_left(self, distance=0.05):
        """Move arm left in cartesian space (positive Y direction)"""
        current_pose = self._get_current_pose_stamped()
        if current_pose is None:
            rospy.logerr("Could not get current pose")
            return False
        
        target_pose = PoseStamped()
        target_pose.header = current_pose.header
        target_pose.pose = current_pose.pose
        target_pose.pose.position.y += distance
        
        rospy.loginfo(f"Moving LEFT by {distance:.3f}m (y: {current_pose.pose.position.y:.3f} -> {target_pose.pose.position.y:.3f})")
        return self.move_to_pose(target_pose)
    
    def move_right(self, distance=0.05):
        """Move arm right in cartesian space (negative Y direction)"""
        current_pose = self._get_current_pose_stamped()
        if current_pose is None:
            rospy.logerr("Could not get current pose")
            return False
        
        target_pose = PoseStamped()
        target_pose.header = current_pose.header
        target_pose.pose = current_pose.pose
        target_pose.pose.position.y -= distance
        
        rospy.loginfo(f"Moving RIGHT by {distance:.3f}m (y: {current_pose.pose.position.y:.3f} -> {target_pose.pose.position.y:.3f})")
        return self.move_to_pose(target_pose)
    
    def run_demo(self):
        """Run a simple demo sequence using waypoints"""
        rospy.loginfo("\n=== Starting Arm Movement Demo (using IK/FK/Waypoints) ===\n")
        
        current_pose = self._get_current_pose_stamped()
        if current_pose is None:
            rospy.logerr("Could not get current pose")
            return
        
        rospy.loginfo(f"Starting position: ({current_pose.pose.position.x:.3f}, "
                     f"{current_pose.pose.position.y:.3f}, {current_pose.pose.position.z:.3f})")
        
        rospy.sleep(1.0)
        
        waypoints = []
        base_x = current_pose.pose.position.x
        base_y = current_pose.pose.position.y
        base_z = current_pose.pose.position.z
        
        rospy.loginfo("1. Planning UP movement...")
        target_pose_1 = PoseStamped()
        target_pose_1.header = current_pose.header
        target_pose_1.pose = current_pose.pose
        target_pose_1.pose.position.z += 0.05
        joint_angles_1 = self._solve_ik(target_pose_1)
        if joint_angles_1:
            waypoint_1 = self._create_waypoint("up", 
                                              (target_pose_1.pose.position.x,
                                               target_pose_1.pose.position.y,
                                               target_pose_1.pose.position.z),
                                              joint_angles_1)
            waypoints.append(waypoint_1)
        
        rospy.loginfo("2. Planning LEFT movement...")
        target_pose_2 = PoseStamped()
        target_pose_2.header = current_pose.header
        target_pose_2.pose = target_pose_1.pose if waypoints else current_pose.pose
        target_pose_2.pose.position.y += 0.05
        joint_angles_2 = self._solve_ik(target_pose_2)
        if joint_angles_2:
            waypoint_2 = self._create_waypoint("left", 
                                              (target_pose_2.pose.position.x,
                                               target_pose_2.pose.position.y,
                                               target_pose_2.pose.position.z),
                                              joint_angles_2)
            waypoints.append(waypoint_2)
        
        rospy.loginfo("3. Planning RIGHT movement...")
        target_pose_3 = PoseStamped()
        target_pose_3.header = current_pose.header
        target_pose_3.pose = target_pose_2.pose
        target_pose_3.pose.position.y -= 0.10
        joint_angles_3 = self._solve_ik(target_pose_3)
        if joint_angles_3:
            waypoint_3 = self._create_waypoint("right", 
                                              (target_pose_3.pose.position.x,
                                               target_pose_3.pose.position.y,
                                               target_pose_3.pose.position.z),
                                              joint_angles_3)
            waypoints.append(waypoint_3)
        
        rospy.loginfo("4. Planning DOWN movement...")
        target_pose_4 = PoseStamped()
        target_pose_4.header = current_pose.header
        target_pose_4.pose = target_pose_3.pose
        target_pose_4.pose.position.z -= 0.05
        joint_angles_4 = self._solve_ik(target_pose_4)
        if joint_angles_4:
            waypoint_4 = self._create_waypoint("down", 
                                              (target_pose_4.pose.position.x,
                                               target_pose_4.pose.position.y,
                                               target_pose_4.pose.position.z),
                                              joint_angles_4)
            waypoints.append(waypoint_4)
        
        if waypoints:
            rospy.loginfo(f"Executing trajectory with {len(waypoints)} waypoints...")
            success = self._execute_trajectory(waypoints, duration_per_point=2.0)
            if success:
                rospy.loginfo("\n=== Demo Completed Successfully ===\n")
            else:
                rospy.logwarn("\n=== Demo Completed with Warnings ===\n")
        else:
            rospy.logerr("Failed to plan waypoints")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Simple Arm Movement Demo')
    parser.add_argument('--direction', choices=['up', 'down', 'left', 'right', 'demo'],
                       default='demo', help='Direction to move (or "demo" for full sequence)')
    parser.add_argument('--distance', type=float, default=0.05,
                       help='Movement distance in meters (default: 0.05m)')
    
    args = parser.parse_args()
    
    demo = ArmMovementDemo()
    
    if args.direction == 'demo':
        demo.run_demo()
    elif args.direction == 'up':
        demo.move_up(args.distance)
    elif args.direction == 'down':
        demo.move_down(args.distance)
    elif args.direction == 'left':
        demo.move_left(args.distance)
    elif args.direction == 'right':
        demo.move_right(args.distance)
    
    rospy.loginfo("Demo finished. Current joint positions:")
    rospy.loginfo(demo.current_joint_positions)

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass

