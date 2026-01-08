#!/usr/bin/env python3
"""
Pick and Place Executor with Custom IK
Executes pick and place operations using custom IK solver and joint trajectory commands
"""

import rospy
import actionlib
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger
from board_mapping.srv import SquareToPose
from pick_place_core.srv import MovePiece, MovePieceResponse, IKSolve
from sensor_msgs.msg import JointState
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

DZ = 0.06

def above(p, dz=DZ):
    q = PoseStamped()
    q.header = p.header
    q.pose = p.pose
    q.pose.position.z += dz
    return q

def move_to_pose(ik_client, traj_client, target_pose, duration=2.0):
    try:
        rospy.loginfo(f"Solving IK for pose: ({target_pose.pose.position.x:.3f}, {target_pose.pose.position.y:.3f}, {target_pose.pose.position.z:.3f})")
        
        ik_req = IKSolve.Request()
        ik_req.target_pose = target_pose
        
        ik_resp = ik_client(ik_req)
        
        if not ik_resp.success:
            rospy.logerr(f"IK solve failed: {ik_resp.message}")
            return False
        
        joint_angles = ik_resp.joint_angles
        
        goal = FollowJointTrajectoryGoal()
        goal.trajectory.joint_names = [
            'elbow_joint',
            'shoulder_lift_joint',
            'shoulder_pan_joint',
            'wrist_1_joint',
            'wrist_2_joint',
            'wrist_3_joint'
        ]
        
        point = JointTrajectoryPoint()
        point.positions = joint_angles
        point.time_from_start = rospy.Duration(duration)
        
        goal.trajectory.points = [point]
        
        traj_client.send_goal(goal)
        traj_client.wait_for_result(timeout=rospy.Duration(duration + 1.0))
        
        if traj_client.get_state() == actionlib.GoalStatus.SUCCEEDED:
            rospy.loginfo("Motion completed successfully")
            return True
        else:
            rospy.logerr(f"Motion failed: {traj_client.get_state()}")
            return False
            
    except Exception as e:
        rospy.logerr(f"Error in move_to_pose: {e}")
        return False

def move_piece(req):
    try:
        rospy.loginfo(f"Received move request: {req.from_square} -> {req.to_square}")
        
        close_srv = rospy.ServiceProxy('/gripper/close', Trigger)
        open_srv = rospy.ServiceProxy('/gripper/open', Trigger)
        square_to_pose = rospy.ServiceProxy('/square_to_pose', SquareToPose)
        
        rospy.wait_for_service('/ik_solve', timeout=5)
        ik_client = rospy.ServiceProxy('/ik_solve', IKSolve)
        
        traj_client = actionlib.SimpleActionClient(
            '/scaled_joint_trajectory_controller/follow_joint_trajectory',
            FollowJointTrajectoryAction
        )
        
        if not traj_client.wait_for_server(timeout=rospy.Duration(5.0)):
            rospy.logerr("Trajectory action server not available")
            return MovePieceResponse(success=False, message="Trajectory server unavailable")
        
        source_pose = square_to_pose(square=req.from_square, z_pick=req.z_pick, yaw=req.yaw).pose
        target_pose = square_to_pose(square=req.to_square, z_pick=req.z_place, yaw=req.yaw).pose
        
        if not move_to_pose(ik_client, traj_client, above(source_pose)):
            return MovePieceResponse(success=False, message="Failed to approach source")
        
        if not move_to_pose(ik_client, traj_client, source_pose):
            return MovePieceResponse(success=False, message="Failed to lower to source")
        
        rospy.loginfo("Closing gripper...")
        close_srv()
        rospy.sleep(0.5)
        
        if not move_to_pose(ik_client, traj_client, above(source_pose)):
            return MovePieceResponse(success=False, message="Failed to lift from source")
        
        if not move_to_pose(ik_client, traj_client, above(target_pose)):
            return MovePieceResponse(success=False, message="Failed to move to target")
        
        if not move_to_pose(ik_client, traj_client, target_pose):
            return MovePieceResponse(success=False, message="Failed to lower to target")
        
        rospy.loginfo("Opening gripper...")
        open_srv()
        rospy.sleep(0.5)
        
        if not move_to_pose(ik_client, traj_client, above(target_pose)):
            return MovePieceResponse(success=False, message="Failed to retreat from target")
        
        rospy.loginfo("Move completed successfully!")
        return MovePieceResponse(success=True, message="Move completed")
        
    except Exception as e:
        rospy.logerr(f"Error executing move: {e}")
        return MovePieceResponse(success=False, message=str(e))

if __name__ == '__main__':
    rospy.init_node('pick_place_executor_with_ik')
    srv = rospy.Service('/move_piece', MovePiece, move_piece)
    rospy.loginfo("pick_place_executor_with_ik ready (service: /move_piece)")
    rospy.spin()

