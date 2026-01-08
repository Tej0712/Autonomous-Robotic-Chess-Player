#!/usr/bin/env python3
"""
Pick and Place Demo
Demonstrates detecting a pawn and moving it to another square
"""

import rospy
from pick_place_core.srv import MovePiece
from chess_robot_msgs.msg import VisionDetection
from std_msgs.msg import String

class PickPlaceDemo:
    """Demo script for pick and place operations"""
    
    def __init__(self):
        rospy.init_node('pick_place_demo', anonymous=True)
        
        # Wait for services
        rospy.loginfo("Waiting for services...")
        rospy.wait_for_service('/move_piece', timeout=30)
        self.move_client = rospy.ServiceProxy('/move_piece', MovePiece)
        
        rospy.loginfo("Pick and place demo ready!")
    
    def execute_move_demo(self, from_square, to_square):
        """
        Execute a pick and place move
        
        Args:
            from_square: Source square (e.g., 'e2')
            to_square: Target square (e.g., 'e4')
        """
        try:
            rospy.loginfo(f"Executing move: {from_square} -> {to_square}")
            
            response = self.move_client(
                from_square=from_square,
                to_square=to_square,
                z_pick=0.02,  # 2cm pick height
                z_place=0.02,  # 2cm place height
                yaw=0.0
            )
            
            if response.success:
                rospy.loginfo(f"Success! Message: {response.message}")
                return True
            else:
                rospy.logerr(f"Failed! Message: {response.message}")
                return False
                
        except rospy.ServiceException as e:
            rospy.logerr(f"Service call failed: {e}")
            return False
    
    def demo_from_vision(self):
        """Demonstrate automatic detection and movement"""
        rospy.loginfo("Waiting for vision detection...")
        
        def vision_callback(msg):
            if msg.detection_success:
                pieces = msg.pieces
                if pieces:
                    first_piece = pieces[0]
                    rospy.loginfo(f"Detected piece: {first_piece.piece_type} at {first_piece.square}")
                    
                    # Move it one square forward
                    from_sq = first_piece.square
                    to_sq = self._move_forward(from_sq)
                    
                    rospy.loginfo(f"Will move from {from_sq} to {to_sq}")
                    self.execute_move_demo(from_sq, to_sq)
        
        sub = rospy.Subscriber('/chess_robot/vision_detection', VisionDetection, vision_callback)
        rospy.spin()
    
    def _move_forward(self, square):
        """Move square one rank forward (for white pawns)"""
        file = square[0]
        rank = int(square[1])
        new_rank = rank + 1
        if new_rank > 8:
            new_rank = rank  # Don't move if at top
        return f"{file}{new_rank}"

def main():
    import sys
    
    demo = PickPlaceDemo()
    
    if len(sys.argv) >= 3:
        # Command line arguments: from_square to_square
        from_square = sys.argv[1]
        to_square = sys.argv[2]
        demo.execute_move_demo(from_square, to_square)
    else:
        # Interactive mode
        print("\n=== Pick and Place Demo ===")
        print("Enter chess move:")
        print("Example: e2 e4")
        print("Press Ctrl+C to exit\n")
        
        while not rospy.is_shutdown():
            try:
                move_input = input("Move: ").strip().split()
                if len(move_input) == 2:
                    from_square = move_input[0].lower()
                    to_square = move_input[1].lower()
                    demo.execute_move_demo(from_square, to_square)
                else:
                    print("Invalid format. Use: from_square to_square")
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except EOFError:
                break

if __name__ == '__main__':
    main()

