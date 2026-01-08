#!/usr/bin/env python3
"""
Chess Move Executor
Uses manually calibrated chess square waypoints to execute chess moves.
"""

import rospy
import sys
import time
from pathlib import Path

script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))

from waypoint_manager import WaypointManager
from move_robot_manual import ManualRobotMover

class ChessMoveExecutor:
    def __init__(self):
        self.manager = WaypointManager()
        self.mover = ManualRobotMover()
    
    def execute_move(self, from_square: str, to_square: str, duration: float = 4.0) -> bool:
        """
        Execute a chess move from one square to another.
        
        Args:
            from_square: Source square (e.g., "e2")
            to_square: Destination square (e.g., "e4")
            duration: Movement duration in seconds (default: 4.0)
        
        Returns:
            True if successful, False otherwise
        """
        from_square = from_square.lower().strip()
        to_square = to_square.lower().strip()
        
        rospy.loginfo(f"Executing move: {from_square} -> {to_square}")
        
        from_drop = self.manager.get_square_waypoint(from_square, "drop")
        from_hover = self.manager.get_square_waypoint(from_square, "hover")
        to_hover = self.manager.get_square_waypoint(to_square, "hover")
        to_drop = self.manager.get_square_waypoint(to_square, "drop")
        
        if not from_drop or not from_hover:
            rospy.logerr(f"Waypoints not found for source square '{from_square}'")
            return False
        
        if not to_hover or not to_drop:
            rospy.logerr(f"Waypoints not found for destination square '{to_square}'")
            return False
        
        rospy.loginfo(f"1. Moving to {from_square} hover...")
        if not self.mover.move_to_joints(from_hover, duration):
            rospy.logerr(f"Failed to move to {from_square} hover")
            return False
        
        rospy.loginfo(f"2. Moving to {from_square} drop (pick up piece)...")
        if not self.mover.move_to_joints(from_drop, duration):
            rospy.logerr(f"Failed to move to {from_square} drop")
            return False
        
        rospy.loginfo(f"Waiting 3 seconds for manual gripper control...")
        time.sleep(3.0)
        
        rospy.loginfo(f"3. Moving back to {from_square} hover...")
        if not self.mover.move_to_joints(from_hover, duration):
            rospy.logerr(f"Failed to move to {from_square} hover")
            return False
        
        rospy.loginfo(f"4. Moving to {to_square} hover...")
        if not self.mover.move_to_joints(to_hover, duration):
            rospy.logerr(f"Failed to move to {to_square} hover")
            return False
        
        rospy.loginfo(f"5. Moving to {to_square} drop (place piece)...")
        if not self.mover.move_to_joints(to_drop, duration):
            rospy.logerr(f"Failed to move to {to_square} drop")
            return False
        
        rospy.loginfo(f"Waiting 3 seconds for manual gripper control...")
        time.sleep(3.0)
        
        rospy.loginfo(f"6. Moving back to {to_square} hover...")
        if not self.mover.move_to_joints(to_hover, duration):
            rospy.logerr(f"Failed to move to {to_square} hover")
            return False
        
        rospy.loginfo(f"[SUCCESS] Move {from_square} -> {to_square} completed!")
        return True
    
    def execute_capture(self, from_square: str, to_square: str, captured_piece_color: str = "black", duration: float = 4.0) -> bool:
        """
        Execute a capture move: first remove captured piece to discard, then move capturing piece.
        
        Args:
            from_square: Source square of capturing piece
            to_square: Destination square (where captured piece is)
            captured_piece_color: Color of captured piece ('white' or 'black')
            duration: Movement duration in seconds (default: 4.0)
        
        Returns:
            True if successful, False otherwise
        """
        from_square = from_square.lower().strip()
        to_square = to_square.lower().strip()
        captured_piece_color = captured_piece_color.lower().strip()
        
        rospy.loginfo(f"Executing capture: {from_square} -> {to_square} (capturing {captured_piece_color} piece)")
        
        discard_waypoint_name = f"discard_{captured_piece_color}"
        discard_waypoint = self.manager.get_waypoint(discard_waypoint_name)
        
        if not discard_waypoint:
            rospy.logerr(f"Discard waypoint '{discard_waypoint_name}' not found")
            return False
        
        to_drop = self.manager.get_square_waypoint(to_square, "drop")
        to_hover = self.manager.get_square_waypoint(to_square, "hover")
        
        if not to_drop or not to_hover:
            rospy.logerr(f"Waypoints not found for destination square '{to_square}'")
            return False
        
        rospy.loginfo(f"1. Moving to {to_square} hover (to capture piece)...")
        if not self.mover.move_to_joints(to_hover, duration):
            rospy.logerr(f"Failed to move to {to_square} hover")
            return False
        
        rospy.loginfo(f"2. Moving to {to_square} drop (pick up captured piece)...")
        if not self.mover.move_to_joints(to_drop, duration):
            rospy.logerr(f"Failed to move to {to_square} drop")
            return False
        
        rospy.loginfo(f"Waiting 3 seconds for manual gripper control...")
        time.sleep(3.0)
        
        rospy.loginfo(f"3. Moving back to {to_square} hover...")
        if not self.mover.move_to_joints(to_hover, duration):
            rospy.logerr(f"Failed to move to {to_square} hover")
            return False
        
        rospy.loginfo(f"4. Moving to discard location ({discard_waypoint_name})...")
        if not self.mover.move_to_joints(discard_waypoint, duration):
            rospy.logerr(f"Failed to move to discard location")
            return False
        
        rospy.loginfo(f"Waiting 3 seconds for manual gripper control (release captured piece)...")
        time.sleep(3.0)
        
        rospy.loginfo(f"5. Moving to {from_square} hover (to pick up capturing piece)...")
        from_hover = self.manager.get_square_waypoint(from_square, "hover")
        from_drop = self.manager.get_square_waypoint(from_square, "drop")
        
        if not from_hover or not from_drop:
            rospy.logerr(f"Waypoints not found for source square '{from_square}'")
            return False
        
        if not self.mover.move_to_joints(from_hover, duration):
            rospy.logerr(f"Failed to move to {from_square} hover")
            return False
        
        rospy.loginfo(f"6. Moving to {from_square} drop (pick up capturing piece)...")
        if not self.mover.move_to_joints(from_drop, duration):
            rospy.logerr(f"Failed to move to {from_square} drop")
            return False
        
        rospy.loginfo(f"Waiting 3 seconds for manual gripper control...")
        time.sleep(3.0)
        
        rospy.loginfo(f"7. Moving back to {from_square} hover...")
        if not self.mover.move_to_joints(from_hover, duration):
            rospy.logerr(f"Failed to move to {from_square} hover")
            return False
        
        rospy.loginfo(f"8. Moving to {to_square} hover...")
        if not self.mover.move_to_joints(to_hover, duration):
            rospy.logerr(f"Failed to move to {to_square} hover")
            return False
        
        rospy.loginfo(f"9. Moving to {to_square} drop (place capturing piece)...")
        if not self.mover.move_to_joints(to_drop, duration):
            rospy.logerr(f"Failed to move to {to_square} drop")
            return False
        
        rospy.loginfo(f"Waiting 3 seconds for manual gripper control...")
        time.sleep(3.0)
        
        rospy.loginfo(f"10. Moving back to {to_square} hover...")
        if not self.mover.move_to_joints(to_hover, duration):
            rospy.logerr(f"Failed to move to {to_square} hover")
            return False
        
        rospy.loginfo(f"[SUCCESS] Capture {from_square} -> {to_square} completed!")
        return True
    
    def execute_capture_promotion(self, from_square: str, to_square: str, captured_piece_color: str = "black", promotion_piece: str = "q", duration: float = 4.0) -> bool:
        """
        Execute a capture with promotion: remove captured piece, move pawn, and promote.
        
        Args:
            from_square: Source square of capturing pawn
            to_square: Destination square (where captured piece is)
            captured_piece_color: Color of captured piece ('white' or 'black')
            promotion_piece: Piece to promote to ('q', 'r', 'b', 'n')
            duration: Movement duration in seconds (default: 4.0)
        
        Returns:
            True if successful, False otherwise
        """
        rospy.loginfo(f"Executing capture with promotion: {from_square} -> {to_square} (capturing {captured_piece_color} piece, promoting to {promotion_piece})")
        
        if not self.execute_capture(from_square, to_square, captured_piece_color, duration):
            return False
        
        rospy.loginfo(f"Promotion: Replace pawn at {to_square} with {promotion_piece.upper()}")
        rospy.loginfo(f"[SUCCESS] Capture with promotion {from_square} -> {to_square} completed!")
        return True
    
    def execute_castling(self, is_white: bool, is_long_castle: bool, duration: float = 4.0) -> bool:
        """
        Execute a castling move: move king and rook.
        
        Args:
            is_white: True if white is castling
            is_long_castle: True for queenside castling, False for kingside
            duration: Movement duration in seconds (default: 4.0)
        
        Returns:
            True if successful, False otherwise
        """
        rank = 1 if is_white else 8
        castle_type = "queenside" if is_long_castle else "kingside"
        
        rospy.loginfo(f"Executing castling: {castle_type} for {'white' if is_white else 'black'}")
        
        if is_long_castle:
            king_from, king_to = f"e{rank}", f"c{rank}"
            rook_from, rook_to = f"a{rank}", f"d{rank}"
        else:
            king_from, king_to = f"e{rank}", f"g{rank}"
            rook_from, rook_to = f"h{rank}", f"f{rank}"
        
        rospy.loginfo(f"Moving king: {king_from} -> {king_to}")
        if not self.execute_move(king_from, king_to, duration):
            rospy.logerr("Failed to move king in castling")
            return False
        
        rospy.loginfo(f"Moving rook: {rook_from} -> {rook_to}")
        if not self.execute_move(rook_from, rook_to, duration):
            rospy.logerr("Failed to move rook in castling")
            return False
        
        rospy.loginfo(f"[SUCCESS] Castling completed!")
        return True
    
    def execute_en_passant(self, from_square: str, to_square: str, duration: float = 4.0) -> bool:
        """
        Execute an en passant capture: remove captured pawn, then move capturing pawn.
        
        Args:
            from_square: Source square of capturing pawn (e.g., "e5")
            to_square: Destination square of capturing pawn (e.g., "d6")
            duration: Movement duration in seconds (default: 4.0)
        
        Returns:
            True if successful, False otherwise
        """
        from_square = from_square.lower().strip()
        to_square = to_square.lower().strip()
        
        rospy.loginfo(f"Executing en passant: {from_square} -> {to_square}")
        
        captured_file = to_square[0]
        captured_rank = from_square[1]
        captured_square = f"{captured_file}{captured_rank}"
        
        captured_piece_color = "black" if int(captured_rank) >= 5 else "white"
        
        rospy.loginfo(f"En passant: capturing pawn at {captured_square} ({captured_piece_color})")
        
        discard_waypoint_name = f"discard_{captured_piece_color}"
        discard_waypoint = self.manager.get_waypoint(discard_waypoint_name)
        
        if not discard_waypoint:
            rospy.logerr(f"Discard waypoint '{discard_waypoint_name}' not found")
            return False
        
        captured_drop = self.manager.get_square_waypoint(captured_square, "drop")
        captured_hover = self.manager.get_square_waypoint(captured_square, "hover")
        
        if not captured_drop or not captured_hover:
            rospy.logerr(f"Waypoints not found for captured square '{captured_square}'")
            return False
        
        rospy.loginfo(f"1. Moving to {captured_square} hover (to remove captured pawn)...")
        if not self.mover.move_to_joints(captured_hover, duration):
            return False
        
        rospy.loginfo(f"2. Moving to {captured_square} drop (pick up captured pawn)...")
        if not self.mover.move_to_joints(captured_drop, duration):
            return False
        
        rospy.loginfo(f"Waiting 3 seconds for manual gripper control...")
        time.sleep(3.0)
        
        rospy.loginfo(f"3. Moving back to {captured_square} hover...")
        if not self.mover.move_to_joints(captured_hover, duration):
            return False
        
        rospy.loginfo(f"4. Moving to discard location ({discard_waypoint_name})...")
        if not self.mover.move_to_joints(discard_waypoint, duration):
            return False
        
        rospy.loginfo(f"Waiting 3 seconds for manual gripper control (release captured pawn)...")
        time.sleep(3.0)
        
        rospy.loginfo(f"5. Moving to {from_square} hover (to pick up capturing pawn)...")
        from_hover = self.manager.get_square_waypoint(from_square, "hover")
        from_drop = self.manager.get_square_waypoint(from_square, "drop")
        to_hover = self.manager.get_square_waypoint(to_square, "hover")
        to_drop = self.manager.get_square_waypoint(to_square, "drop")
        
        if not from_hover or not from_drop or not to_hover or not to_drop:
            rospy.logerr(f"Waypoints not found for en passant move")
            return False
        
        if not self.mover.move_to_joints(from_hover, duration):
            return False
        
        rospy.loginfo(f"6. Moving to {from_square} drop (pick up capturing pawn)...")
        if not self.mover.move_to_joints(from_drop, duration):
            return False
        
        rospy.loginfo(f"Waiting 3 seconds for manual gripper control...")
        time.sleep(3.0)
        
        rospy.loginfo(f"7. Moving back to {from_square} hover...")
        if not self.mover.move_to_joints(from_hover, duration):
            return False
        
        rospy.loginfo(f"8. Moving to {to_square} hover...")
        if not self.mover.move_to_joints(to_hover, duration):
            return False
        
        rospy.loginfo(f"9. Moving to {to_square} drop (place capturing pawn)...")
        if not self.mover.move_to_joints(to_drop, duration):
            return False
        
        rospy.loginfo(f"Waiting 3 seconds for manual gripper control...")
        time.sleep(3.0)
        
        rospy.loginfo(f"10. Moving back to {to_square} hover...")
        if not self.mover.move_to_joints(to_hover, duration):
            return False
        
        rospy.loginfo(f"[SUCCESS] En passant {from_square} -> {to_square} completed!")
        return True
    
    def move_to_square(self, square: str, position_type: str = "hover", duration: float = 4.0) -> bool:
        """
        Move robot to a specific chess square.
        
        Args:
            square: Chess square (e.g., "e4")
            position_type: "drop" or "hover" (default: "hover")
            duration: Movement duration in seconds (default: 4.0)
        
        Returns:
            True if successful, False otherwise
        """
        square = square.lower().strip()
        joints = self.manager.get_square_waypoint(square, position_type)
        
        if not joints:
            rospy.logerr(f"Waypoint not found for square '{square}' {position_type}")
            return False
        
        rospy.loginfo(f"Moving to {square} {position_type}...")
        return self.mover.move_to_joints(joints, duration)

def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  rosrun chess_ros_bridge chess_move_executor.py <from_square> <to_square> [options]")
        print("  rosrun chess_ros_bridge chess_move_executor.py <square> [position_type] [duration]")
        print("\nOptions:")
        print("  --capture [white|black]  Execute capture move")
        print("  --castling [white|black] [long|short]  Execute castling")
        print("  --en-passant  Execute en passant")
        print("  --promotion [q|r|b|n]  Execute promotion")
        print("\nExamples:")
        print("  rosrun chess_ros_bridge chess_move_executor.py e2 e4")
        print("  rosrun chess_ros_bridge chess_move_executor.py e2 e4 --capture black")
        print("  rosrun chess_ros_bridge chess_move_executor.py e1 g1 --castling white short")
        print("  rosrun chess_ros_bridge chess_move_executor.py e4 hover")
        sys.exit(1)
    
    executor = ChessMoveExecutor()
    
    if len(sys.argv) == 2:
        square = sys.argv[1]
        executor.move_to_square(square)
    elif len(sys.argv) == 3:
        arg1 = sys.argv[1]
        arg2 = sys.argv[2]
        
        if arg2 in ["drop", "hover"]:
            executor.move_to_square(arg1, arg2)
        else:
            executor.execute_move(arg1, arg2)
    elif len(sys.argv) >= 4:
        arg1 = sys.argv[1]
        arg2 = sys.argv[2]
        
        if arg2 in ["drop", "hover"]:
            if len(sys.argv) == 4:
                duration = float(sys.argv[3])
                executor.move_to_square(arg1, arg2, duration)
            else:
                executor.move_to_square(arg1, arg2)
        else:
            from_square = arg1
            to_square = arg2
            duration = 4.0
            
            if len(sys.argv) >= 4:
                flags = {}
                i = 3
                while i < len(sys.argv):
                    arg = sys.argv[i]
                    if arg == "--capture":
                        flags["capture"] = True
                        if i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith("--"):
                            flags["captured_color"] = sys.argv[i + 1]
                            i += 1
                        else:
                            flags["captured_color"] = "black"
                    elif arg == "--castling":
                        flags["castling"] = True
                        if i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith("--"):
                            flags["castling_color"] = sys.argv[i + 1]
                            i += 1
                        else:
                            flags["castling_color"] = "white"
                        if i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith("--"):
                            flags["castling_type"] = sys.argv[i + 1]
                            i += 1
                        else:
                            flags["castling_type"] = "short"
                    elif arg == "--en-passant":
                        flags["en_passant"] = True
                    elif arg == "--promotion":
                        flags["promotion"] = True
                        if i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith("--"):
                            flags["promotion_piece"] = sys.argv[i + 1]
                            i += 1
                        else:
                            flags["promotion_piece"] = "q"
                    else:
                        try:
                            duration = float(arg)
                        except ValueError:
                            rospy.logerr(f"Invalid argument: {arg}")
                            sys.exit(1)
                    i += 1
                
                if flags.get("en_passant"):
                    executor.execute_en_passant(from_square, to_square, duration)
                elif flags.get("castling"):
                    is_white = flags.get("castling_color", "white").lower() == "white"
                    is_long = flags.get("castling_type", "short").lower() == "long"
                    executor.execute_castling(is_white, is_long, duration)
                elif flags.get("capture") and flags.get("promotion"):
                    captured_color = flags.get("captured_color", "black")
                    promotion_piece = flags.get("promotion_piece", "q")
                    executor.execute_capture_promotion(from_square, to_square, captured_color, promotion_piece, duration)
                elif flags.get("capture"):
                    captured_color = flags.get("captured_color", "black")
                    executor.execute_capture(from_square, to_square, captured_color, duration)
                elif flags.get("promotion"):
                    promotion_piece = flags.get("promotion_piece", "q")
                    rospy.loginfo(f"Promotion: Replace pawn at {to_square} with {promotion_piece.upper()}")
                    executor.execute_move(from_square, to_square, duration)
                else:
                    executor.execute_move(from_square, to_square, duration)
            else:
                executor.execute_move(from_square, to_square, duration)
    else:
        print("Invalid arguments")
        sys.exit(1)

if __name__ == '__main__':
    rospy.init_node('chess_move_executor', anonymous=True)
    time.sleep(0.5)
    try:
        main()
    except rospy.ROSInterruptException:
        pass

