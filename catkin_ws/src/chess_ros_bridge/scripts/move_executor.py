#!/usr/bin/env python3
"""
Simplified Move Executor
Can be called from your Python application to execute moves via ROS
"""

import rospy
import sys
from std_msgs.msg import String

def execute_move(move_uci: str):
    """
    Execute a chess move by publishing to ROS topic
    
    Usage from your Python app:
        from chess_ros_bridge.scripts.move_executor import execute_move
        execute_move("e2e4")
    """
    # Publisher
    pub = rospy.Publisher('/chess_robot/detected_move', String, queue_size=10)
    
    # Wait for subscriber
    rospy.sleep(1)
    
    # Publish move
    pub.publish(move_uci)
    rospy.loginfo(f"Published move to execute: {move_uci}")

if __name__ == '__main__':
    rospy.init_node('move_executor', anonymous=True)
    if len(sys.argv) > 1:
        execute_move(sys.argv[1])
    else:
        print("Usage: move_executor.py <move_uci>")
        print("Example: move_executor.py e2e4")

