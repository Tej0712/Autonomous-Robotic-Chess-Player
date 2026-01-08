#!/usr/bin/env python3
"""
Simple Manual Robot Movement Script
Move robot to specific joint angles using command-line arguments or interactive mode

Usage:
    # Move to specific joint angles (action client mode)
    rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19

    # Move using direct topic publish (matches manual rostopic pub command)
    rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19 --direct

    # Move to current position (safety check)
    rosrun chess_ros_bridge move_robot_manual.py --current

    # Interactive mode (enter waypoints one by one)
    rosrun chess_ros_bridge move_robot_manual.py --interactive [--direct]
"""

import rospy
import actionlib
import sys
import time
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal, FollowJointTrajectoryActionGoal
from trajectory_msgs.msg import JointTrajectoryPoint
from sensor_msgs.msg import JointState

class ManualRobotMover:
    def __init__(self):
        self.joint_traj_client = actionlib.SimpleActionClient(
            '/scaled_pos_joint_traj_controller/follow_joint_trajectory',
            FollowJointTrajectoryAction
        )
        
        self.current_joint_state = None
        self.joint_state_sub = rospy.Subscriber('/joint_states', JointState, self._joint_state_callback)
        
        rospy.loginfo("Waiting for trajectory action server...")
        if not self.joint_traj_client.wait_for_server(timeout=rospy.Duration(10.0)):
            rospy.logerr("Failed to connect to trajectory action server!")
            rospy.logerr("Make sure the robot driver is running:")
            rospy.logerr("  roslaunch ur_robot_driver ur10e_bringup.launch robot_ip:=192.168.56.100")
            sys.exit(1)
        
        rospy.loginfo("Waiting for joint state...")
        try:
            rospy.wait_for_message('/joint_states', JointState, timeout=5.0)
        except rospy.ROSException:
            rospy.logerr("No joint state received. Robot may not be connected.")
            sys.exit(1)
        
        rospy.loginfo("Robot mover ready!")
    
    def _joint_state_callback(self, msg):
        if len(msg.position) >= 6:
            self.current_joint_state = msg
    
    def get_current_joint_positions(self):
        """Get current joint positions in command order"""
        if self.current_joint_state is None:
            return None
        
        joint_list = list(self.current_joint_state.position[:6])
        return joint_list
    
    def move_to_joints(self, joint_angles, duration=4.0, use_direct_pub=False):
        """
        Move robot to specified joint angles
        
        Args:
            joint_angles: List of 6 joint angles in command order:
                [elbow, shoulder_lift, shoulder_pan, wrist_1, wrist_2, wrist_3]
            duration: Time to reach target (seconds)
            use_direct_pub: If True, publish directly to goal topic (like manual command)
        
        Returns:
            True if successful, False otherwise
        """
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
        
        rospy.loginfo(f"Moving to joints: {joint_angles}")
        rospy.loginfo(f"Duration: {duration} seconds")
        
        if use_direct_pub:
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
            rospy.loginfo("Published directly to goal topic (matches manual command)")
            rospy.sleep(duration + 0.5)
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
                    rospy.loginfo("Motion completed successfully!")
                    return True
                else:
                    rospy.logwarn(f"Motion completed with state: {state}")
                    return True
            else:
                rospy.logerr("Motion timed out")
                return False

def print_usage():
    print(__doc__)
    print("\nJoint Order:")
    print("  [elbow_joint, shoulder_lift_joint, shoulder_pan_joint, wrist_1_joint, wrist_2_joint, wrist_3_joint]")
    print("\nExample from lab:")
    print("  rosrun chess_ros_bridge move_robot_manual.py 1.37 1.0 -0.355 -2.08 -1.47 0.19")

def main():
    rospy.init_node('move_robot_manual', anonymous=True)
    time.sleep(0.5)
    mover = ManualRobotMover()
    
    if len(sys.argv) == 1:
        print_usage()
        sys.exit(0)
    
    if sys.argv[1] == '--help' or sys.argv[1] == '-h':
        print_usage()
        sys.exit(0)
    
    if sys.argv[1] == '--current':
        current = mover.get_current_joint_positions()
        if current:
            print(f"Current joint positions: {current}")
            print(f"\nTo move to this position:")
            print(f"  rosrun chess_ros_bridge move_robot_manual.py {' '.join(map(str, current))}")
        else:
            print("Could not get current joint positions")
        sys.exit(0)
    
    if sys.argv[1] == '--interactive':
        print("\n=== Interactive Robot Movement ===")
        print("Enter joint angles (6 values) or 'q' to quit")
        print("Format: elbow shoulder_lift shoulder_pan wrist_1 wrist_2 wrist_3")
        print("Example: 1.37 1.0 -0.355 -2.08 -1.47 0.19")
        print("\nUse '--direct' flag to publish directly (matches manual command)")
        print()
        
        use_direct = '--direct' in sys.argv
        
        while not rospy.is_shutdown():
            try:
                current = mover.get_current_joint_positions()
                if current:
                    print(f"\nCurrent position: {current}")
                
                user_input = input("Enter joint angles (or 'q' to quit): ").strip()
                
                if user_input.lower() == 'q':
                    print("Exiting...")
                    break
                
                if not user_input:
                    continue
                
                try:
                    angles = [float(x) for x in user_input.split()]
                    if len(angles) != 6:
                        print("Error: Need exactly 6 joint angles")
                        continue
                    
                    duration_input = input("Duration in seconds (default 4.0): ").strip()
                    duration = float(duration_input) if duration_input else 4.0
                    
                    success = mover.move_to_joints(angles, duration, use_direct_pub=use_direct)
                    if success:
                        print("Movement completed!")
                    else:
                        print("Movement failed!")
                        
                except ValueError as e:
                    print(f"Error: Invalid input - {e}")
                except KeyboardInterrupt:
                    print("\nExiting...")
                    break
                    
            except EOFError:
                break
        
        sys.exit(0)
    
    use_direct = '--direct' in sys.argv
    args_list = [arg for arg in sys.argv[1:] if arg != '--direct']
    
    if len(args_list) < 6:
        print("Error: Need 6 joint angles as arguments")
        print("Usage: rosrun chess_ros_bridge move_robot_manual.py <elbow> <shoulder_lift> <shoulder_pan> <wrist_1> <wrist_2> <wrist_3> [duration] [--direct]")
        print("\nUse --direct flag to publish directly to goal topic (matches manual rostopic pub command)")
        sys.exit(1)
    
    try:
        joint_angles = [float(args_list[i]) for i in range(6)]
        duration = float(args_list[6]) if len(args_list) > 6 else 4.0
        
        print(f"Moving robot to: {joint_angles}")
        print(f"Duration: {duration} seconds")
        if use_direct:
            print("Mode: Direct topic publish (matches manual command)")
        else:
            print("Mode: Action client")
        
        success = mover.move_to_joints(joint_angles, duration, use_direct_pub=use_direct)
        
        if success:
            print("Movement completed successfully!")
            sys.exit(0)
        else:
            print("Movement failed!")
            sys.exit(1)
            
    except ValueError as e:
        print(f"Error: Invalid joint angle values - {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(1)

if __name__ == '__main__':
    main()

