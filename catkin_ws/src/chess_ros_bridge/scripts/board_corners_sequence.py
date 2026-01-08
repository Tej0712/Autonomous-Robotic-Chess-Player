#!/usr/bin/env python3
"""
Board Corners Sequence Script
Moves robot through a sequence: Home -> Board Hover -> Corners -> Board Hover -> Home

Sequence:
1. Home
2. Board Hover
3. Bottom Left Corner
4. Board Hover
5. Bottom Right Corner
6. Board Hover
7. Top Left Corner
8. Board Hover
9. Top Right Corner
10. Board Hover
11. Home

Usage:
    rosrun chess_ros_bridge board_corners_sequence.py [--direct] [--gripper]
    
    --direct: Publish directly to goal topic (matches manual command)
    --gripper: Enable gripper open/close at waypoints (requires gripper services)
"""

import rospy
import actionlib
import sys
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal, FollowJointTrajectoryActionGoal
from trajectory_msgs.msg import JointTrajectoryPoint
from std_srvs.srv import Trigger

class BoardCornersSequence:
    def __init__(self, use_direct_pub=False, use_gripper=False):
        rospy.init_node('board_corners_sequence', anonymous=True)
        
        self.use_direct_pub = use_direct_pub
        self.use_gripper = use_gripper
        
        if not use_direct_pub:
            self.joint_traj_client = actionlib.SimpleActionClient(
                '/scaled_pos_joint_traj_controller/follow_joint_trajectory',
                FollowJointTrajectoryAction
            )
            
            rospy.loginfo("Waiting for trajectory action server...")
            if not self.joint_traj_client.wait_for_server(timeout=rospy.Duration(10.0)):
                rospy.logerr("Failed to connect to trajectory action server!")
                rospy.logerr("Make sure the robot driver is running:")
                rospy.logerr("  roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100")
                sys.exit(1)
        
        if use_gripper:
            rospy.loginfo("Waiting for gripper services...")
            try:
                rospy.wait_for_service('/gripper/open', timeout=5.0)
                rospy.wait_for_service('/gripper/close', timeout=5.0)
                self.gripper_open = rospy.ServiceProxy('/gripper/open', Trigger)
                self.gripper_close = rospy.ServiceProxy('/gripper/close', Trigger)
                rospy.loginfo("Gripper services ready!")
            except rospy.ROSException:
                rospy.logwarn("Gripper services not available. Continuing without gripper control.")
                self.use_gripper = False
        
        self.waypoints = {
            'home': [1.8686745802508753, -1.5514381688884278, -0.45022374788393194, -1.8840352497496546, -1.5315478483783167, 0.21213199198246002],
            'board_hover': [1.510339085255758, -0.9686088722995301, -0.3574298063861292, -2.132265707055563, -1.5508230368243616, 0.30425572395324707],
            'bottom_left': [0.6243937651263636, -0.38891442239794927, -0.24725705782045537, -1.8046542606749476, -1.5695703665362757, 0.44897472858428955],
            'bottom_right': [1.6036699453936976, -0.8896942895701905, -0.07832366624941045, -2.2463680706419886, -1.5760954062091272, 0.5973213315010071],
            'top_left': [1.1454160849200647, -0.649073914890625, -0.5626309553729456, -2.024551054040426, -1.5793212095843714, 0.051355939358472824],
            'top_right': [2.053112808858053, -1.1152404111674805, -0.5183599630938929, -2.4863163433470667, -1.4873622099505823, 0.06779474765062332]
        }
        
        self.sequence = [
            'home',
            'board_hover',
            'bottom_left',
            'board_hover',
            'bottom_right',
            'board_hover',
            'top_left',
            'board_hover',
            'top_right',
            'board_hover',
            'home'
        ]
        
        self.gripper_actions = {
            # Example: Add gripper actions at specific waypoints
            # 'bottom_left': 'close',  # Close gripper at bottom_left
            # 'top_right': 'open',     # Open gripper at top_right
        }
        
        rospy.loginfo("Board corners sequence ready!")
    
    def move_to_joints(self, joint_angles, duration=4.0, waypoint_name=""):
        """Move robot to specified joint angles"""
        if len(joint_angles) != 6:
            rospy.logerr(f"Expected 6 joint angles, got {len(joint_angles)}")
            return False
        
        joint_names = [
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
        
        if self.use_direct_pub:
            action_goal = FollowJointTrajectoryActionGoal()
            action_goal.goal.trajectory.joint_names = joint_names
            action_goal.goal.trajectory.points = [point]
            
            pub = rospy.Publisher(
                '/scaled_pos_joint_traj_controller/follow_joint_trajectory/goal',
                FollowJointTrajectoryActionGoal,
                queue_size=1
            )
            rospy.sleep(0.1)
            pub.publish(action_goal)
            rospy.loginfo(f"Published to {waypoint_name} (direct mode)")
            rospy.sleep(duration + 1.0)
            return True
        else:
            goal = FollowJointTrajectoryGoal()
            goal.trajectory.joint_names = joint_names
            goal.trajectory.points = [point]
            
            self.joint_traj_client.send_goal(goal)
            success = self.joint_traj_client.wait_for_result(timeout=rospy.Duration(duration + 2.0))
            
            if success:
                state = self.joint_traj_client.get_state()
                if state == actionlib.GoalStatus.SUCCEEDED:
                    rospy.loginfo(f"Reached {waypoint_name} successfully")
                    return True
                else:
                    rospy.logwarn(f"{waypoint_name} completed with state: {state}")
                    return True
            else:
                rospy.logerr(f"Failed to reach {waypoint_name} (timeout)")
                return False
    
    def run_sequence(self, duration=4.0, gripper_delay=1.0):
        """Execute the complete sequence"""
        rospy.loginfo("Starting board corners sequence...")
        rospy.loginfo(f"Sequence: {' -> '.join(self.sequence)}")
        rospy.loginfo(f"Duration per waypoint: {duration} seconds")
        if self.use_gripper:
            rospy.loginfo(f"Gripper control: ENABLED (delay: {gripper_delay}s)")
        else:
            rospy.loginfo("Gripper control: DISABLED")
        rospy.loginfo("=" * 60)
        
        for i, waypoint_name in enumerate(self.sequence, 1):
            joint_angles = self.waypoints[waypoint_name]
            
            rospy.loginfo(f"\n[{i}/{len(self.sequence)}] Moving to: {waypoint_name}")
            rospy.loginfo(f"Joint angles: {joint_angles}")
            
            success = self.move_to_joints(joint_angles, duration, waypoint_name)
            
            if not success:
                rospy.logerr(f"Failed at waypoint {i}: {waypoint_name}")
                rospy.logerr("Aborting sequence")
                return False
            
            if self.use_gripper and waypoint_name in self.gripper_actions:
                action = self.gripper_actions[waypoint_name]
                rospy.loginfo(f"Gripper action at {waypoint_name}: {action}")
                if action == 'open':
                    try:
                        self.gripper_open()
                        rospy.sleep(gripper_delay)
                    except Exception as e:
                        rospy.logwarn(f"Gripper open failed: {e}")
                elif action == 'close':
                    try:
                        self.gripper_close()
                        rospy.sleep(gripper_delay)
                    except Exception as e:
                        rospy.logwarn(f"Gripper close failed: {e}")
            
            rospy.loginfo(f"Completed waypoint {i}/{len(self.sequence)}: {waypoint_name}")
            rospy.sleep(0.5)
        
        rospy.loginfo("\n" + "=" * 60)
        rospy.loginfo("Board corners sequence completed successfully!")
        return True

def main():
    use_direct = '--direct' in sys.argv
    use_gripper = '--gripper' in sys.argv
    
    if '--help' in sys.argv or '-h' in sys.argv:
        print(__doc__)
        print("\nWaypoints:")
        for name, angles in BoardCornersSequence(False, False).waypoints.items():
            print(f"  {name}: {angles}")
        print("\nGripper Actions:")
        print("  To add gripper actions, edit the gripper_actions dictionary in the script")
        print("  Example: sequence.gripper_actions['bottom_left'] = 'close'")
        sys.exit(0)
    
    try:
        sequence = BoardCornersSequence(use_direct_pub=use_direct, use_gripper=use_gripper)
        
        if use_direct:
            rospy.loginfo("Using direct publish mode (matches manual command)")
        else:
            rospy.loginfo("Using action client mode")
        
        duration = 4.0
        gripper_delay = 1.0
        
        args_list = [arg for arg in sys.argv[1:] if arg not in ['--direct', '--gripper']]
        if args_list:
            try:
                duration = float(args_list[0])
                if len(args_list) > 1:
                    gripper_delay = float(args_list[1])
            except (ValueError, IndexError):
                pass
        
        if use_gripper:
            rospy.loginfo("Gripper control enabled. Edit gripper_actions dictionary to customize.")
            rospy.logwarn("NOTE: If gripper doesn't physically move, check GRIPPER_NOT_WORKING_ISSUE.md")
        
        success = sequence.run_sequence(duration, gripper_delay)
        
        if success:
            rospy.loginfo("Sequence completed successfully!")
            sys.exit(0)
        else:
            rospy.logerr("Sequence failed!")
            sys.exit(1)
            
    except KeyboardInterrupt:
        rospy.loginfo("\nSequence interrupted by user")
        sys.exit(1)
    except Exception as e:
        rospy.logerr(f"Error: {e}")
        import traceback
        rospy.logerr(traceback.format_exc())
        sys.exit(1)

if __name__ == '__main__':
    main()

