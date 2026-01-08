#!/usr/bin/env python3
"""
Pick and Place Executor - DEPRECATED (Use simple_executor.py instead)
This file is kept for reference but should not be used.
Use simple_executor.py which has no MoveIt dependencies.
"""

import rospy
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger
from board_mapping.srv import SquareToPose
from pick_place_core.srv import MovePiece, MovePieceResponse

def move_piece(req):
    """DEPRECATED: Use simple_executor.py instead"""
    rospy.logerr("This executor is deprecated! Use simple_executor.py instead.")
    return MovePieceResponse(success=False, message="Use simple_executor.py - no MoveIt needed")

def main():
    rospy.init_node('deprecated_executor')
    rospy.logerr("DEPRECATED EXECUTOR - Use simple_executor.py instead!")
    rospy.logerr("This executor requires MoveIt which causes build issues.")
    rospy.logerr("Run: rosrun pick_place_core simple_executor.py")
    rospy.spin()

if __name__ == '__main__':
    main()