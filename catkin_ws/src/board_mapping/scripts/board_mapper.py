#!/usr/bin/env python3
import rospy
import math
from geometry_msgs.msg import PoseStamped, Quaternion
from board_mapping.srv import SquareToPose, SquareToPoseResponse

def quaternion_from_euler(roll, pitch, yaw):
    """Convert Euler angles to quaternion (replaces tf.transformations)"""
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    
    q = Quaternion()
    q.w = cr * cp * cy + sr * sp * sy
    q.x = sr * cp * cy - cr * sp * sy
    q.y = cr * sp * cy + sr * cp * sy
    q.z = cr * cp * sy - sr * sp * cy
    return q

# Square size and origin in the 'board' frame (tune these)
S = 0.037  # 37mm per square
X0, Y0 = 0.0, 0.0  # a1 corner as board origin

def handle(req):
    sq = req.square.strip().lower()
    assert len(sq) == 2 and sq[0] in "abcdefgh" and sq[1].isdigit(), "bad square"
    file = "abcdefgh".index(sq[0])      # 0..7
    rank = int(sq[1]) - 1               # 0..7
    x = X0 + (file + 0.5) * S
    y = Y0 + (rank + 0.5) * S

    p = PoseStamped()
    p.header.frame_id = 'board'
    p.pose.position.x = x
    p.pose.position.y = y
    p.pose.position.z = req.z_pick

    # tool pointing down (pi about X), yaw about Z from request
    q = quaternion_from_euler(3.14159, 0.0, req.yaw)
    p.pose.orientation = q

    return SquareToPoseResponse(p)

if __name__ == '__main__':
    rospy.init_node('board_mapper')
    srv = rospy.Service('/square_to_pose', SquareToPose, handle)
    rospy.loginfo("board_mapper ready (frame: 'board')")
    rospy.spin()
