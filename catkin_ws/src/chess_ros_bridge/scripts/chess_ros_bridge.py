#!/usr/bin/env python3
"""
Chess ROS Bridge
Connects your vision/chess application to ROS robot control

This node receives chess moves from your application and executes them via ROS services.
"""

import rospy
import chess
import sys
import os
from pathlib import Path
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from chess_robot_msgs.msg import ChessMove, GameState, VisionDetection
from pick_place_core.srv import MovePiece, MovePieceResponse
from board_mapping.srv import SquareToPose, SquareToPoseResponse

# Add your src directory to path
project_root = Path(__file__).parent.parent.parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'src'))

try:
    from chess_engine.enhanced_chess_engine import EnhancedChessEngine
    ENGINE_AVAILABLE = True
except ImportError:
    ENGINE_AVAILABLE = False
    rospy.logwarn("Enhanced chess engine not available")

class ChessROSBridge:
    """Bridge between chess application and ROS robot control"""
    
    def __init__(self):
        rospy.init_node('chess_ros_bridge', anonymous=True)
        
        # Initialize chess engine
        if ENGINE_AVAILABLE:
            try:
                engine_path = rospy.get_param('~engine_path', '/usr/games/stockfish')
                self.chess_engine = EnhancedChessEngine(engine_path=engine_path, skill_level=10)
                if self.chess_engine.start_engine():
                    rospy.loginfo("Chess engine started successfully")
                else:
                    rospy.logerr("Failed to start chess engine")
                    self.chess_engine = None
            except Exception as e:
                rospy.logerr(f"Failed to initialize chess engine: {e}")
                self.chess_engine = None
        else:
            self.chess_engine = None
        
        # Publishers
        self.game_state_pub = rospy.Publisher('/chess_robot/game_state', 
                                               GameState, queue_size=10)
        self.move_completed_pub = rospy.Publisher('/chess_robot/move_completed',
                                                   String, queue_size=10)
        
        # Service clients for robot control
        rospy.loginfo("Waiting for board_mapping service...")
        rospy.wait_for_service('/square_to_pose', timeout=30)
        self.square_to_pose_client = rospy.ServiceProxy('/square_to_pose', SquareToPose)
        
        rospy.loginfo("Waiting for pick_place service...")
        rospy.wait_for_service('/move_piece', timeout=30)
        self.move_piece_client = rospy.ServiceProxy('/move_piece', MovePiece)
        
        rospy.loginfo("Waiting for gripper services...")
        rospy.wait_for_service('/gripper/open', timeout=30)
        rospy.wait_for_service('/gripper/close', timeout=30)
        
        from std_srvs.srv import Trigger
        self.gripper_open = rospy.ServiceProxy('/gripper/open', Trigger)
        self.gripper_close = rospy.ServiceProxy('/gripper/close', Trigger)
        
        # Subscribers
        rospy.Subscriber('/chess_robot/detected_move', String, self.handle_detected_move)
        rospy.Subscriber('/chess_robot/vision_detection', VisionDetection, self.handle_vision_detection)
        
        # Board configuration
        self.z_pick = rospy.get_param('~z_pick', 0.02)  # Pick height
        self.z_place = rospy.get_param('~z_place', 0.02)  # Place height
        self.yaw = rospy.get_param('~yaw', 0.0)
        
        rospy.loginfo("Chess ROS Bridge initialized and ready!")
    
    def handle_detected_move(self, msg):
        """
        Handle a detected move from vision system
        msg.data should be in UCI format (e.g., "e2e4")
        """
        move_uci = msg.data.strip()
        rospy.loginfo(f"Received move: {move_uci}")
        
        # Execute the move
        success = self.execute_chess_move(move_uci)
        
        # Publish completion status
        self.move_completed_pub.publish(move_uci if success else "failed")
        
        # Update game state
        self.publish_game_state()
    
    def handle_vision_detection(self, msg):
        """Handle vision detection results"""
        if msg.detection_success and msg.board_state.is_valid:
            fen = msg.board_state.fen
            rospy.loginfo(f"Vision detection: FEN = {fen}")
            
            # Update chess engine if available
            if self.chess_engine:
                self.chess_engine.set_position(fen)
    
    def execute_chess_move(self, move_uci: str) -> bool:
        """
        Execute a chess move via ROS services
        
        Args:
            move_uci: Move in UCI format (e.g., "e2e4")
            
        Returns:
            True if successful, False otherwise
        """
        if len(move_uci) < 4:
            rospy.logerr(f"Invalid move format: {move_uci}")
            return False
        
        # Parse move
        from_square = move_uci[:2]
        to_square = move_uci[2:4]
        
        rospy.loginfo(f"Executing move: {from_square} -> {to_square}")
        
        try:
            # Get poses for squares
            from_pose_resp = self.square_to_pose_client(
                square=from_square,
                z_pick=self.z_pick,
                yaw=self.yaw
            )
            from_pose = from_pose_resp.pose
            
            to_pose_resp = self.square_to_pose_client(
                square=to_square,
                z_pick=self.z_place,
                yaw=self.yaw
            )
            to_pose = to_pose_resp.pose
            
            # Execute move via pick_place service
            move_resp = self.move_piece_client(
                source=from_pose,
                target=to_pose
            )
            
            if move_resp.success:
                rospy.loginfo(f"Move executed successfully: {move_uci}")
                
                # Update chess engine if available
                if self.chess_engine:
                    try:
                        self.chess_engine.make_move(move_uci)
                    except Exception as e:
                        rospy.logwarn(f"Failed to update chess engine: {e}")
                
                return True
            else:
                rospy.logerr(f"Move execution failed: {move_resp.message}")
                return False
                
        except rospy.ServiceException as e:
            rospy.logerr(f"Service call failed: {e}")
            return False
        except Exception as e:
            rospy.logerr(f"Error executing move: {e}")
            return False
    
    def publish_game_state(self):
        """Publish current game state"""
        if not self.chess_engine:
            return
        
        try:
            msg = GameState()
            msg.current_fen = self.chess_engine.get_fen()
            msg.move_number = self.chess_engine.board.fullmove_number
            msg.game_over = self.chess_engine.is_game_over()
            
            if msg.game_over:
                msg.game_result = self.chess_engine.board.result()
            
            # Get whose turn
            if self.chess_engine.board.turn == chess.WHITE:
                msg.player_to_move = "white"
            else:
                msg.player_to_move = "black"
            
            # Check status
            msg.is_check = self.chess_engine.board.is_check()
            msg.is_checkmate = self.chess_engine.board.is_checkmate()
            msg.is_stalemate = self.chess_engine.board.is_stalemate()
            
            self.game_state_pub.publish(msg)
            
        except Exception as e:
            rospy.logerr(f"Error publishing game state: {e}")
    
    def get_engine_suggestion(self) -> str:
        """
        Get the best move suggestion from engine
        
        Returns:
            UCI move string or empty string
        """
        if not self.chess_engine:
            return ""
        
        try:
            move = self.chess_engine.get_best_move(time_limit=1.0)
            if move:
                rospy.loginfo(f"Engine suggestion: {move}")
                return move
            return ""
        except Exception as e:
            rospy.logerr(f"Error getting engine suggestion: {e}")
            return ""
    
    def run(self):
        """Main loop"""
        rate = rospy.Rate(1)  # 1 Hz - publish game state
        while not rospy.is_shutdown():
            self.publish_game_state()
            rate.sleep()

if __name__ == '__main__':
    try:
        bridge = ChessROSBridge()
        bridge.run()
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        rospy.logerr(f"Fatal error: {e}")

