#!/usr/bin/env python3
import rospy
from std_srvs.srv import Trigger, TriggerResponse
from robotiq_msgs.msg import CModelCommand

pub = None
command = None

def init_command():
    cmd = CModelCommand()
    cmd.rACT = 1
    cmd.rGTO = 1
    cmd.rSP = 255
    cmd.rFR = 150
    return cmd

def open_cb(_):
    global command
    command.rPR = 0
    pub.publish(command)
    rospy.loginfo("Gripper command sent: OPEN (rPR=0)")
    return TriggerResponse(success=True, message="opened")

def close_cb(_):
    global command
    command.rPR = 255
    pub.publish(command)
    rospy.loginfo("Gripper command sent: CLOSE (rPR=255)")
    return TriggerResponse(success=True, message="closed")

if __name__ == "__main__":
    rospy.init_node("gripper_server")
    
    command = init_command()
    pub = rospy.Publisher("command", CModelCommand, queue_size=10)
    
    rospy.sleep(1.0)
    
    pub.publish(command)
    rospy.loginfo("Gripper initialized and activated")
    
    rospy.Service("/gripper/open",  Trigger, open_cb)
    rospy.Service("/gripper/close", Trigger, close_cb)
    rospy.loginfo("gripper_server ready (services: /gripper/open, /gripper/close)")
    rospy.loginfo("Publishing to topic: command")
    rospy.spin()
