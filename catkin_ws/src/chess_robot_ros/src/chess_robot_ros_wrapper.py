#!/usr/bin/env python3
"""
Chess Robot ROS Wrapper
Simple wrapper that calls your existing run.py and start_all.sh
"""

import rospy
import sys
import os
import subprocess
import signal
import time
import threading
from pathlib import Path

class ChessRobotROSWrapper:
    """
    Simple ROS wrapper that uses your existing chess robot system
    """
    
    def __init__(self):
        rospy.init_node('chess_robot_ros_wrapper', anonymous=True)
        
        # Get project root
        self.project_root = rospy.get_param('~project_root', 
                                          os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))
        
        # ROS parameters
        self.sim = rospy.get_param('~sim', True)
        self.camera_id = rospy.get_param('~camera_id', 0)
        self.model_path = rospy.get_param('~model_path', 
                                        os.path.join(self.project_root, 'Model/Retrained_best.pt'))
        self.engine_path = rospy.get_param('~engine_path', '/usr/games/stockfish')
        
        # Process for your existing system
        self.chess_system_process = None
        
        rospy.loginfo("Chess Robot ROS Wrapper initialized")
        rospy.loginfo(f"Project root: {self.project_root}")
        rospy.loginfo(f"Simulation mode: {self.sim}")
        rospy.loginfo(f"Camera ID: {self.camera_id}")
        rospy.loginfo(f"Model path: {self.model_path}")
        rospy.loginfo(f"Engine path: {self.engine_path}")
        
        # Start your existing system
        self.start_existing_system()
    
    def start_existing_system(self):
        """Start your existing chess robot system"""
        try:
            os.chdir(self.project_root)
            
            if self.sim:
                # In simulation mode, start your vision system
                cmd = [sys.executable, 'run.py', '--live', '--camera', str(self.camera_id)]
                rospy.loginfo(f"Starting your vision system: {' '.join(cmd)}")
            else:
                # In real robot mode, use your start_all.sh
                cmd = ['bash', 'start_all.sh']
                rospy.loginfo(f"Starting your full system: {' '.join(cmd)}")
            
            self.chess_system_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid,
                cwd=self.project_root
            )
            
            rospy.loginfo("Your chess robot system started successfully")
            
            # Monitor the process in a separate thread
            self.monitor_thread = threading.Thread(target=self.monitor_process)
            self.monitor_thread.daemon = True
            self.monitor_thread.start()
            
        except Exception as e:
            rospy.logerr(f"Failed to start your system: {e}")
    
    def monitor_process(self):
        """Monitor the running process"""
        while not rospy.is_shutdown() and self.chess_system_process:
            # Check if process is still running
            if self.chess_system_process.poll() is not None:
                rospy.logwarn("Your chess system process ended unexpectedly")
                break
            
            # Read output
            try:
                # Non-blocking read
                if self.chess_system_process.stdout.readable():
                    output = self.chess_system_process.stdout.readline()
                    if output:
                        rospy.loginfo(f"Chess System: {output.decode().strip()}")
            except:
                pass
            
            time.sleep(0.1)
    
    def stop_system(self):
        """Stop your existing system"""
        if self.chess_system_process:
            try:
                os.killpg(os.getpgid(self.chess_system_process.pid), signal.SIGTERM)
                self.chess_system_process.wait(timeout=5)
                rospy.loginfo("Your chess system stopped")
            except (subprocess.TimeoutExpired, ProcessLookupError):
                try:
                    os.killpg(os.getpgid(self.chess_system_process.pid), signal.SIGKILL)
                    rospy.logwarn("Your chess system force killed")
                except ProcessLookupError:
                    pass
            except Exception as e:
                rospy.logerr(f"Error stopping your system: {e}")
    
    def cleanup(self):
        """Cleanup on shutdown"""
        self.stop_system()

def main():
    try:
        wrapper = ChessRobotROSWrapper()
        
        # Register cleanup handler
        def signal_handler(signum, frame):
            rospy.loginfo("Shutting down...")
            wrapper.cleanup()
            sys.exit(0)
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        # Keep the node running
        rospy.spin()
        
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        rospy.logerr(f"ROS wrapper error: {e}")
    finally:
        if 'wrapper' in locals():
            wrapper.cleanup()

if __name__ == '__main__':
    main()
