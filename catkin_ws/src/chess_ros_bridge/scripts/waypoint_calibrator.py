#!/usr/bin/env python3
"""
Waypoint Calibrator - Interactive tool to verify and calibrate robot waypoints
Allows you to test each waypoint and verify the robot position visually.
"""

import rospy
import sys
import os
from pathlib import Path

script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))

from waypoint_manager import WaypointManager
from move_robot_manual import ManualRobotMover

class WaypointCalibrator:
    def __init__(self):
        self.manager = WaypointManager()
        self.mover = ManualRobotMover()
        
    def print_menu(self):
        print("\n" + "="*60)
        print("    WAYPOINT CALIBRATOR")
        print("="*60)
        print("1. List all waypoints")
        print("2. Test a waypoint (move robot to it)")
        print("3. Save current position as waypoint")
        print("4. Delete a waypoint")
        print("5. View current joint positions")
        print("6. Test full sequence (home -> hover -> home)")
        print("7. Test corner sequence")
        print("8. List chess square waypoints")
        print("9. Save current position as chess square waypoint")
        print("10. Test chess square waypoint")
        print("q. Quit")
        print("="*60)
    
    def list_waypoints(self):
        waypoints = self.manager.list_waypoints()
        if waypoints:
            print("\nSaved waypoints:")
            for i, name in enumerate(waypoints, 1):
                joints = self.manager.get_waypoint(name)
                print(f"  {i}. {name}: {joints}")
        else:
            print("\nNo waypoints saved")
    
    def test_waypoint(self):
        waypoints = self.manager.list_waypoints()
        if not waypoints:
            print("\nNo waypoints available")
            return
        
        print("\nAvailable waypoints:")
        for i, name in enumerate(waypoints, 1):
            print(f"  {i}. {name}")
        
        try:
            choice = input("\nEnter waypoint name or number: ").strip()
            
            if choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(waypoints):
                    waypoint_name = waypoints[idx]
                else:
                    print("Invalid number")
                    return
            else:
                waypoint_name = choice
            
            if waypoint_name not in waypoints:
                print(f"Waypoint '{waypoint_name}' not found")
                return
            
            joints = self.manager.get_waypoint(waypoint_name)
            if joints:
                print(f"\nMoving to waypoint: {waypoint_name}")
                print(f"Joint angles: {joints}")
                
                duration_input = input("Duration in seconds (default 4.0): ").strip()
                duration = float(duration_input) if duration_input else 4.0
                
                success = self.mover.move_to_joints(joints, duration)
                if success:
                    print(f"\n[SUCCESS] Robot moved to {waypoint_name}")
                    verify = input("\nIs the robot in the correct position? (y/n): ").strip().lower()
                    if verify == 'n':
                        save_new = input("Save current position as new waypoint? (y/n): ").strip().lower()
                        if save_new == 'y':
                            new_name = input("Enter new waypoint name: ").strip()
                            if new_name:
                                self.manager.save_current_as_waypoint(new_name)
                                print(f"Saved current position as '{new_name}'")
                else:
                    print(f"\n[FAILED] Could not move to {waypoint_name}")
        except (ValueError, KeyboardInterrupt) as e:
            print(f"\nError: {e}")
    
    def save_current(self):
        name = input("\nEnter waypoint name: ").strip()
        if not name:
            print("Invalid name")
            return
        
        current = self.manager.get_current_joint_positions()
        if current is None:
            print("Could not get current joint positions")
            return
        
        print(f"\nCurrent joint positions: {current}")
        confirm = input(f"Save as '{name}'? (y/n): ").strip().lower()
        
        if confirm == 'y':
            self.manager.save_current_as_waypoint(name)
            print(f"Saved waypoint '{name}'")
    
    def delete_waypoint(self):
        waypoints = self.manager.list_waypoints()
        if not waypoints:
            print("\nNo waypoints available")
            return
        
        print("\nAvailable waypoints:")
        for i, name in enumerate(waypoints, 1):
            print(f"  {i}. {name}")
        
        choice = input("\nEnter waypoint name or number to delete: ").strip()
        
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(waypoints):
                waypoint_name = waypoints[idx]
            else:
                print("Invalid number")
                return
        else:
            waypoint_name = choice
        
        if waypoint_name in waypoints:
            confirm = input(f"Delete waypoint '{waypoint_name}'? (y/n): ").strip().lower()
            if confirm == 'y':
                self.manager.delete_waypoint(waypoint_name)
                print(f"Deleted waypoint '{waypoint_name}'")
        else:
            print(f"Waypoint '{waypoint_name}' not found")
    
    def view_current(self):
        current = self.manager.get_current_joint_positions()
        if current:
            print(f"\nCurrent joint positions: {current}")
            print("\nTo save this position:")
            print(f"  rosrun chess_ros_bridge move_robot_manual.py {' '.join(map(str, current))}")
        else:
            print("\nCould not get current joint positions")
    
    def test_sequence(self):
        """Test a sequence: home -> board_hover -> home"""
        print("\nTesting sequence: home -> board_hover -> home")
        
        home = self.manager.get_waypoint("home")
        hover = self.manager.get_waypoint("board_hover")
        
        if not home:
            print("Error: 'home' waypoint not found")
            return
        if not hover:
            print("Error: 'board_hover' waypoint not found")
            return
        
        print("\n1. Moving to home...")
        if not self.mover.move_to_joints(home, 4.0):
            print("Failed to move to home")
            return
        
        input("\nPress Enter to continue to board hover...")
        
        print("\n2. Moving to board hover...")
        if not self.mover.move_to_joints(hover, 4.0):
            print("Failed to move to board hover")
            return
        
        input("\nPress Enter to return to home...")
        
        print("\n3. Returning to home...")
        if not self.mover.move_to_joints(home, 4.0):
            print("Failed to return to home")
            return
        
        print("\n[SUCCESS] Sequence completed!")
    
    def test_corners(self):
        """Test corner sequence"""
        corners = ["top_left_corner", "top_right_corner", "bottom_right_corner", "bottom_left_corner"]
        
        print("\nTesting corner sequence...")
        
        for corner in corners:
            joints = self.manager.get_waypoint(corner)
            if not joints:
                print(f"Error: '{corner}' waypoint not found")
                continue
            
            print(f"\nMoving to {corner}...")
            if not self.mover.move_to_joints(joints, 4.0):
                print(f"Failed to move to {corner}")
                return
            
            input(f"\nPress Enter to continue to next corner...")
        
        print("\n[SUCCESS] Corner sequence completed!")
    
    def list_chess_squares(self):
        """List all chess squares with saved waypoints"""
        squares = self.manager.list_chess_squares()
        if squares:
            print(f"\nChess squares with waypoints ({len(squares)}):")
            for square in sorted(squares):
                drop_exists = self.manager.has_square_waypoint(square, "drop")
                hover_exists = self.manager.has_square_waypoint(square, "hover")
                status = []
                if drop_exists:
                    status.append("drop")
                if hover_exists:
                    status.append("hover")
                print(f"  {square}: {', '.join(status) if status else 'none'}")
        else:
            print("\nNo chess square waypoints saved")
    
    def save_chess_square_waypoint(self):
        """Save current position as a chess square waypoint"""
        square = input("\nEnter chess square (e.g., e4, a1): ").strip().lower()
        if not square or len(square) != 2:
            print("Invalid square format. Use format like 'e4' or 'a1'")
            return
        
        if square[0] not in "abcdefgh" or not square[1].isdigit():
            print("Invalid square. File must be a-h, rank must be 1-8")
            return
        
        position_type = input("Position type (drop/hover): ").strip().lower()
        if position_type not in ["drop", "hover"]:
            print("Position type must be 'drop' or 'hover'")
            return
        
        current = self.manager.get_current_joint_positions()
        if current is None:
            print("Could not get current joint positions")
            return
        
        print(f"\nCurrent joint positions: {current}")
        confirm = input(f"Save as '{square}' {position_type}? (y/n): ").strip().lower()
        
        if confirm == 'y':
            if self.manager.save_current_as_square_waypoint(square, position_type):
                print(f"Saved '{square}' {position_type} waypoint")
            else:
                print("Failed to save waypoint")
        else:
            print("Cancelled")
    
    def test_chess_square_waypoint(self):
        """Test moving to a chess square waypoint"""
        squares = self.manager.list_chess_squares()
        if not squares:
            print("\nNo chess square waypoints available")
            return
        
        print("\nAvailable chess squares:")
        for i, square in enumerate(sorted(squares), 1):
            print(f"  {i}. {square}")
        
        try:
            choice = input("\nEnter square name or number: ").strip().lower()
            
            if choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(squares):
                    square_name = sorted(squares)[idx]
                else:
                    print("Invalid number")
                    return
            else:
                square_name = choice
            
            if square_name not in squares:
                print(f"Square '{square_name}' not found")
                return
            
            position_type = input("Position type (drop/hover, default: drop): ").strip().lower()
            if not position_type:
                position_type = "drop"
            elif position_type not in ["drop", "hover"]:
                print("Position type must be 'drop' or 'hover'")
                return
            
            joints = self.manager.get_square_waypoint(square_name, position_type)
            if not joints:
                print(f"Waypoint not found for '{square_name}' {position_type}")
                return
            
            print(f"\nMoving to {square_name} {position_type}...")
            print(f"Joint angles: {joints}")
            
            duration_input = input("Duration in seconds (default 4.0): ").strip()
            duration = float(duration_input) if duration_input else 4.0
            
            success = self.mover.move_to_joints(joints, duration)
            if success:
                print(f"\n[SUCCESS] Robot moved to {square_name} {position_type}")
            else:
                print(f"\n[FAILED] Could not move to {square_name} {position_type}")
                
        except (ValueError, KeyboardInterrupt) as e:
            print(f"\nError: {e}")
    
    def run(self):
        """Main interactive loop"""
        print("\n" + "="*60)
        print("    WAYPOINT CALIBRATOR")
        print("="*60)
        print("This tool helps you verify and calibrate robot waypoints.")
        print("Make sure the robot is connected and ready.")
        print("="*60)
        
        while not rospy.is_shutdown():
            try:
                self.print_menu()
                choice = input("\nSelect option: ").strip().lower()
                
                if choice == 'q':
                    print("\nExiting...")
                    break
                elif choice == '1':
                    self.list_waypoints()
                elif choice == '2':
                    self.test_waypoint()
                elif choice == '3':
                    self.save_current()
                elif choice == '4':
                    self.delete_waypoint()
                elif choice == '5':
                    self.view_current()
                elif choice == '6':
                    self.test_sequence()
                elif choice == '7':
                    self.test_corners()
                elif choice == '8':
                    self.list_chess_squares()
                elif choice == '9':
                    self.save_chess_square_waypoint()
                elif choice == '10':
                    self.test_chess_square_waypoint()
                else:
                    print("Invalid choice")
                
                input("\nPress Enter to continue...")
                
            except KeyboardInterrupt:
                print("\n\nInterrupted by user")
                break
            except Exception as e:
                print(f"\nError: {e}")
                import traceback
                traceback.print_exc()

if __name__ == '__main__':
    rospy.init_node('waypoint_calibrator', anonymous=True)
    try:
        calibrator = WaypointCalibrator()
        calibrator.run()
    except rospy.ROSInterruptException:
        pass

