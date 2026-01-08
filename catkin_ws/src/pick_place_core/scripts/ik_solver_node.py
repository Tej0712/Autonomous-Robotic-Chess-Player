#!/usr/bin/env python3
"""
IK Solver Node for UR10e
Uses custom IK implementation to solve for joint angles given target poses
"""

import rospy
import sys
import os
import math
from pathlib import Path
from geometry_msgs.msg import PoseStamped, Quaternion
from pick_place_core.srv import IKSolve, IKSolveResponse
import numpy as np

def euler_from_quaternion(quaternion):
    """Convert quaternion to Euler angles (replaces tf.transformations)"""
    x, y, z, w = quaternion.x, quaternion.y, quaternion.z, quaternion.w
    
    # Roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    
    # Pitch (y-axis rotation)
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = math.copysign(math.pi / 2, sinp)  # use 90 degrees if out of range
    else:
        pitch = math.asin(sinp)
    
    # Yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    
    return roll, pitch, yaw

home_dir = Path(__file__).parent.parent.parent.parent.parent
project_root = home_dir / 'sd07_joseph_hoane_1'
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'src'))

from robot_control.kinematics.inverse_kinematics import ur10e_partial_inverse_kinematics
from robot_control.kinematics.joint_vector import JointVector

def handle_ik_solve(req):
    """Solve IK for given target pose"""
    try:
        pose = req.target_pose.pose
        
        target_x = pose.position.x
        target_y = pose.position.y
        target_z = pose.position.z
        
        target_pos = (target_x, target_y, target_z)
        
        rospy.loginfo(f"Solving IK for position: ({target_x:.3f}, {target_y:.3f}, {target_z:.3f})")
        
        joint_solution = ur10e_partial_inverse_kinematics(
            target_pos=target_pos,
            initial_q_hat=None,
            bone_joints_lower_bounds=[-np.pi, -np.pi, -np.pi],
            bone_joints_upper_bounds=[np.pi, np.pi, np.pi],
            tol=1e-5,
            max_iter=10000
        )
        
        joint_angles = joint_solution.as_list()
        
        rospy.loginfo(f"IK solution: {joint_angles}")
        
        return IKSolveResponse(
            success=True,
            joint_angles=joint_angles,
            message="IK solved successfully"
        )
        
    except Exception as e:
        rospy.logerr(f"Error solving IK: {e}")
        return IKSolveResponse(
            success=False,
            joint_angles=[],
            message=f"Error: {str(e)}"
        )

if __name__ == '__main__':
    rospy.init_node('ik_solver')
    srv = rospy.Service('/ik_solve', IKSolve, handle_ik_solve)
    rospy.loginfo("IK solver ready (service: /ik_solve)")
    rospy.spin()

