"""
Vision to MuJoCo Integration Manager

Connects the chess vision pipeline with MuJoCo simulation for complete
vision-to-simulation integration with real-time board state updates.
"""

import sys
import cv2
import numpy as np
import time
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import threading
import queue

# Add project paths
sys.path.append(str(Path(__file__).parent.parent))

# Import vision components
from vision.hybrid_chess_detector import HybridChessDetector
from vision.chess_state_validator import ChessStateValidator

# Import chess engine
from chess_engine.stockfish_wrapper import StockfishWrapper

# Import MuJoCo simulation
from simulation.enhanced_chess_robot.enhanced_chess_robot import EnhancedChessRobot
from simulation.enhanced_chess_robot.inverse_kinematics import ChessPieceIK

# Import chess library
import chess

logger = logging.getLogger(__name__)

class VisionMuJoCoIntegration:
    """
    Complete integration between chess vision pipeline and MuJoCo simulation.
    
    Features:
    - Real-time vision processing with camera feed
    - Automatic FEN generation and validation
    - MuJoCo simulation state synchronization
    - Chess engine integration for move validation
    - Real-time visualization and feedback
    """
    
    def __init__(self, 
                 yolo_weights_path: Optional[str] = None,
                 stockfish_skill: int = 10,
                 use_viewer: bool = True,
                 camera_id: int = 0,
):
        """
        Initialize the vision-to-MuJoCo integration.
        
        Args:
            yolo_weights_path: Path to trained YOLO model weights
            stockfish_skill: Stockfish engine skill level (0-20)
            use_viewer: Whether to use MuJoCo viewer
            camera_id: Camera device ID for live detection
        """
        self.logger = logging.getLogger(__name__)
        self.use_viewer = use_viewer
        self.camera_id = camera_id
        
        # Initialize components
        self.vision_detector = HybridChessDetector(yolo_weights_path=yolo_weights_path)
        self.chess_engine = StockfishWrapper(skill_level=stockfish_skill)
        self.mujoco_robot = EnhancedChessRobot(use_viewer=use_viewer)
        
        # Initialize inverse kinematics solver
        self.chess_ik = ChessPieceIK(
            self.mujoco_robot.model, 
            self.mujoco_robot.data,
            end_effector_body='wrist_3_link'
        )
        
        # State management
        self.current_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        self.previous_fen = None
        self.board = chess.Board()
        self.game_running = False
        
        # Threading for real-time processing
        self.vision_thread = None
        self.processing_queue = queue.Queue(maxsize=5)
        self.running = False
        
        # Statistics
        self.frame_count = 0
        self.detection_count = 0
        self.last_detection_time = 0
        self.processing_times = []
        
        self.logger.info("Vision-MuJoCo Integration initialized")
    
    def start_engine(self) -> bool:
        """Start the chess engine."""
        try:
            success = self.chess_engine.start_engine()
            if success:
                self.logger.info("Chess engine started successfully")
            else:
                self.logger.error("Failed to start chess engine")
            return success
        except Exception as e:
            self.logger.error(f"Error starting chess engine: {e}")
            return False
    
    def initialize_camera(self) -> bool:
        """Initialize camera for live detection."""
        try:
            from vision.camera_utils import initialize_camera_robust
            
            self.cap = initialize_camera_robust(self.camera_id)
            if self.cap is None:
                raise RuntimeError(f"Failed to open camera {self.camera_id}")
            
            try:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                self.cap.set(cv2.CAP_PROP_FPS, 30)
            except Exception as e:
                self.logger.warning(f"Could not set camera properties: {e}")
            
            self.logger.info("Camera initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize camera: {e}")
            return False
    
    def start_vision_processing(self):
        """Start the vision processing thread."""
        if self.vision_thread is not None and self.vision_thread.is_alive():
            self.logger.warning("Vision processing already running")
            return
        
        self.running = True
        self.vision_thread = threading.Thread(target=self._vision_processing_loop, daemon=True)
        self.vision_thread.start()
        self.logger.info("Vision processing started")
    
    def stop_vision_processing(self):
        """Stop the vision processing thread."""
        self.running = False
        if self.vision_thread is not None:
            self.vision_thread.join(timeout=2.0)
        self.logger.info("Vision processing stopped")
    
    def _vision_processing_loop(self):
        """Main vision processing loop running in separate thread."""
        while self.running:
            try:
                ret, frame = self.cap.read()
                if not ret:
                    self.logger.warning("Failed to read frame from camera")
                    time.sleep(0.1)
                    continue
                
                self.frame_count += 1
                
                # Process frame (non-blocking)
                if not self.processing_queue.full():
                    self.processing_queue.put(frame)
                
                # Update MuJoCo viewer
                if self.use_viewer:
                    self.mujoco_robot.render_viewer()
                
                time.sleep(0.033)  # ~30 FPS
                
            except Exception as e:
                self.logger.error(f"Error in vision processing loop: {e}")
                time.sleep(0.1)
    
    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Process a single frame and update simulation state.
        
        Args:
            frame: Input camera frame
            
        Returns:
            Processing results dictionary
        """
        start_time = time.time()
        
        try:
            # Run vision detection
            results = self.vision_detector.process_image(frame)
            
            if results['success']:
                detected_fen = results['fen']
                
                # Validate and correct FEN
                validation_results = self.vision_detector.validator.validate_and_correct_detections(
                    results['piece_detections']
                )
                
                corrected_fen = validation_results['corrected_fen']
                
                # Check if board state changed
                if corrected_fen != self.current_fen:
                    self.logger.info(f"Board state changed: {self.current_fen} -> {corrected_fen}")
                    self.previous_fen = self.current_fen
                    self.current_fen = corrected_fen
                    
                    # Update chess board
                    try:
                        self.board.set_fen(corrected_fen)
                        self.detection_count += 1
                        self.last_detection_time = time.time()
                        
                        # Update MuJoCo simulation
                        self._update_mujoco_state(corrected_fen)
                        
                    except Exception as e:
                        self.logger.error(f"Failed to update chess board: {e}")
                
                processing_time = time.time() - start_time
                self.processing_times.append(processing_time)
                
                # Keep only recent processing times
                if len(self.processing_times) > 100:
                    self.processing_times = self.processing_times[-50:]
                
                return {
                    'success': True,
                    'fen': corrected_fen,
                    'method_used': results['method_used'],
                    'validation_confidence': validation_results['confidence_score'],
                    'processing_time': processing_time,
                    'frame_count': self.frame_count,
                    'detection_count': self.detection_count
                }
            else:
                return {
                    'success': False,
                    'error': results['error_message'],
                    'processing_time': time.time() - start_time
                }
                
        except Exception as e:
            self.logger.error(f"Error processing frame: {e}")
            return {
                'success': False,
                'error': str(e),
                'processing_time': time.time() - start_time
            }
    
    def _update_mujoco_state(self, fen: str):
        """Update MuJoCo simulation state based on FEN."""
        try:
            # Parse FEN to get piece positions
            new_board = chess.Board(fen)
            
            # Compare with previous state to detect moves
            if self.previous_fen:
                prev_board = chess.Board(self.previous_fen)
                move = self._detect_move(prev_board, new_board)
                
                if move:
                    self.logger.info(f"Detected move: {move}")
                    self._execute_robot_move(move)
            else:
                # Initial state - set up pieces
                self.logger.info("Setting up initial board state")
                self._setup_initial_board(new_board)
            
            self.logger.info(f"MuJoCo state updated with FEN: {fen[:50]}...")
            
        except Exception as e:
            self.logger.error(f"Failed to update MuJoCo state: {e}")
    
    def _detect_move(self, prev_board: chess.Board, new_board: chess.Board) -> Optional[str]:
        """
        Detect the move made between two board states.
        
        Args:
            prev_board: Previous board state
            new_board: New board state
            
        Returns:
            UCI move string or None if no move detected
        """
        try:
            # Find the move that transforms prev_board to new_board
            for move in prev_board.legal_moves:
                test_board = prev_board.copy()
                test_board.push(move)
                
                # Compare piece positions
                if self._boards_equal(test_board, new_board):
                    return move.uci()
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error detecting move: {e}")
            return None
    
    def _boards_equal(self, board1: chess.Board, board2: chess.Board) -> bool:
        """Check if two boards have the same piece positions."""
        try:
            # Compare FEN strings (excluding move counters)
            fen1 = board1.fen().split(' ')[0]
            fen2 = board2.fen().split(' ')[0]
            return fen1 == fen2
        except:
            return False
    
    def _execute_robot_move(self, move_uci: str):
        """
        Execute a robot move using inverse kinematics.
        
        Args:
            move_uci: UCI move string (e.g., 'e2e4')
        """
        try:
            from_square = move_uci[:2]
            to_square = move_uci[2:]
            
            self.logger.info(f"Executing robot move: {from_square} -> {to_square}")
            
            # Execute the move using IK
            move_result = self.chess_ik.execute_move(from_square, to_square)
            
            if move_result['success']:
                self.logger.info(f"Robot move completed successfully in {move_result['total_time']:.2f}s")
            else:
                self.logger.error(f"Robot move failed: {move_result}")
                
        except Exception as e:
            self.logger.error(f"Error executing robot move: {e}")
    
    def _setup_initial_board(self, board: chess.Board):
        """Set up the initial board state in MuJoCo."""
        try:
            # For now, just log the setup
            # In a full implementation, this would position all pieces
            self.logger.info("Setting up initial board state in MuJoCo")
            
            # Implement piece positioning based on FEN
            # This would involve:
            # 1. Parsing the FEN to get piece positions
            # 2. Using IK to position each piece
            # 3. Updating the simulation state
            
        except Exception as e:
            self.logger.error(f"Error setting up initial board: {e}")
    
    def get_engine_move(self, time_limit: float = 2.0) -> Optional[str]:
        """Get the best move from the chess engine."""
        try:
            if not self.game_running:
                return None
            
            move_uci = self.chess_engine.get_best_move(self.current_fen, time_limit)
            if move_uci:
                self.logger.info(f"Engine suggests move: {move_uci}")
                return move_uci
            return None
            
        except Exception as e:
            self.logger.error(f"Error getting engine move: {e}")
            return None
    
    def validate_human_move(self, move_uci: str) -> bool:
        """Validate a human move using the chess engine."""
        try:
            return self.chess_engine.validate_move(self.current_fen, move_uci)
        except Exception as e:
            self.logger.error(f"Error validating move: {e}")
            return False
    
    def execute_move(self, move_uci: str) -> bool:
        """Execute a move in both chess engine and MuJoCo simulation."""
        try:
            # Validate move
            if not self.validate_human_move(move_uci):
                self.logger.error(f"Invalid move: {move_uci}")
                return False
            
            # Execute in chess engine
            new_fen = self.chess_engine.make_move(self.current_fen, move_uci)
            if new_fen:
                self.current_fen = new_fen
                self.board.set_fen(new_fen)
                
                # Update MuJoCo simulation
                self._update_mujoco_state(new_fen)
                
                self.logger.info(f"Move executed: {move_uci}")
                return True
            return False
            
        except Exception as e:
            self.logger.error(f"Error executing move: {e}")
            return False
    
    def execute_robot_move(self, from_square: str, to_square: str) -> Dict[str, Any]:
        """
        Execute a robot move using inverse kinematics.
        
        Args:
            from_square: Source square (e.g., 'e2')
            to_square: Destination square (e.g., 'e4')
            
        Returns:
            Move execution results
        """
        try:
            move_result = self.chess_ik.execute_move(from_square, to_square)
            
            if move_result['success']:
                # Update chess engine state
                move_uci = from_square + to_square
                if self.validate_human_move(move_uci):
                    new_fen = self.chess_engine.make_move(self.current_fen, move_uci)
                    if new_fen:
                        self.current_fen = new_fen
                        self.board.set_fen(new_fen)
                        self.logger.info(f"Robot move {move_uci} executed and chess state updated")
                    else:
                        self.logger.warning(f"Robot move executed but chess engine update failed")
                else:
                    self.logger.warning(f"Robot move executed but move {move_uci} is invalid in current position")
            
            return move_result
            
        except Exception as e:
            self.logger.error(f"Error executing robot move: {e}")
            return {'success': False, 'error': str(e)}
    
    def move_to_square(self, square: str, action: str = 'pick') -> Dict[str, Any]:
        """
        Move robot to a specific square.
        
        Args:
            square: Chess square (e.g., 'e4')
            action: Action type ('pick' or 'place')
            
        Returns:
            Movement results
        """
        try:
            if action == 'pick':
                result_q, success, stats = self.chess_ik.pick_piece(square)
            elif action == 'place':
                result_q, success, stats = self.chess_ik.place_piece(square)
            else:
                raise ValueError(f"Invalid action: {action}")
            
            return {
                'success': success,
                'joint_angles': result_q,
                'stats': stats,
                'action': action,
                'square': square
            }
            
        except Exception as e:
            self.logger.error(f"Error moving to square {square}: {e}")
            return {'success': False, 'error': str(e)}
    
    def go_home(self) -> Dict[str, Any]:
        """Move robot to home position."""
        try:
            result_q, success, stats = self.chess_ik.go_home()
            
            return {
                'success': success,
                'joint_angles': result_q,
                'stats': stats,
                'action': 'home'
            }
            
        except Exception as e:
            self.logger.error(f"Error going home: {e}")
            return {'success': False, 'error': str(e)}
    
    def start_game(self):
        """Start a new chess game."""
        try:
            # Start chess engine
            if not self.start_engine():
                raise RuntimeError("Failed to start chess engine")
            
            # Initialize camera
            if not self.initialize_camera():
                raise RuntimeError("Failed to initialize camera")
            
            # Reset game state
            self.current_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
            self.board = chess.Board()
            self.game_running = True
            
            # Start vision processing
            self.start_vision_processing()
            
            self.logger.info("Chess game started successfully")
            self.logger.info("Vision processing active - watching for board changes")
            
        except Exception as e:
            self.logger.error(f"Failed to start game: {e}")
            raise
    
    def stop_game(self):
        """Stop the chess game and cleanup resources."""
        try:
            self.game_running = False
            self.stop_vision_processing()
            
            if hasattr(self, 'cap'):
                self.cap.release()
            
            self.chess_engine.stop_engine()
            
            self.logger.info("Game stopped and resources cleaned up")
            
        except Exception as e:
            self.logger.error(f"Error stopping game: {e}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get processing statistics."""
        avg_processing_time = np.mean(self.processing_times) if self.processing_times else 0.0
        
        return {
            'frame_count': self.frame_count,
            'detection_count': self.detection_count,
            'detection_rate': self.detection_count / max(1, self.frame_count),
            'avg_processing_time': avg_processing_time,
            'fps': 1.0 / max(0.001, avg_processing_time),
            'last_detection_time': self.last_detection_time,
            'current_fen': self.current_fen,
            'game_running': self.game_running
        }
    
    def run_interactive_demo(self):
        """Run an interactive demo of the vision-MuJoCo integration."""
        print("\n" + "="*80)
        print("    VISION-MUJOCO INTEGRATION DEMO")
        print("    Real-time chess vision with MuJoCo simulation")
        print("="*80 + "\n")
        
        try:
            # Start the game
            self.start_game()
            
            print("Game started! Commands:")
            print("  'move <uci>' - Execute a move (e.g., 'move e2e4')")
            print("  'robot <from> <to>' - Execute robot move (e.g., 'robot e2 e4')")
            print("  'pick <square>' - Move robot to pick from square")
            print("  'place <square>' - Move robot to place on square")
            print("  'home' - Move robot to home position")
            print("  'engine' - Get engine's best move")
            print("  'stats' - Show processing statistics")
            print("  'fen' - Show current FEN")
            print("  'board' - Show current board")
            print("  'quit' - Exit demo")
            print()
            
            while self.game_running:
                try:
                    command = input("Enter command: ").strip().lower()
                    
                    if command == 'quit':
                        break
                    elif command == 'stats':
                        stats = self.get_statistics()
                        print(f"\nStatistics:")
                        print(f"  Frames processed: {stats['frame_count']}")
                        print(f"  Detections: {stats['detection_count']}")
                        print(f"  Detection rate: {stats['detection_rate']:.2%}")
                        print(f"  Avg processing time: {stats['avg_processing_time']:.3f}s")
                        print(f"  FPS: {stats['fps']:.1f}")
                        print()
                    elif command == 'fen':
                        print(f"Current FEN: {self.current_fen}")
                    elif command == 'board':
                        print(f"\n{self.board}")
                    elif command == 'engine':
                        move = self.get_engine_move()
                        if move:
                            print(f"Engine suggests: {move}")
                        else:
                            print("No move available")
                    elif command.startswith('move '):
                        move_uci = command[5:].strip()
                        if self.execute_move(move_uci):
                            print(f"Move {move_uci} executed successfully")
                        else:
                            print(f"Failed to execute move {move_uci}")
                    elif command.startswith('robot '):
                        parts = command[6:].strip().split()
                        if len(parts) == 2:
                            from_square, to_square = parts
                            result = self.execute_robot_move(from_square, to_square)
                            if result['success']:
                                print(f"Robot move {from_square} -> {to_square} executed successfully")
                                print(f"  Time: {result['total_time']:.2f}s")
                            else:
                                print(f"Robot move failed: {result.get('error', 'Unknown error')}")
                        else:
                            print("Usage: robot <from_square> <to_square> (e.g., 'robot e2 e4')")
                    elif command.startswith('pick '):
                        square = command[5:].strip()
                        result = self.move_to_square(square, 'pick')
                        if result['success']:
                            print(f"Robot moved to pick from {square}")
                            print(f"  Iterations: {result['stats']['iterations']}")
                        else:
                            print(f"Failed to move to {square}: {result.get('error', 'Unknown error')}")
                    elif command.startswith('place '):
                        square = command[6:].strip()
                        result = self.move_to_square(square, 'place')
                        if result['success']:
                            print(f"Robot moved to place on {square}")
                            print(f"  Iterations: {result['stats']['iterations']}")
                        else:
                            print(f"Failed to move to {square}: {result.get('error', 'Unknown error')}")
                    elif command == 'home':
                        result = self.go_home()
                        if result['success']:
                            print("Robot moved to home position")
                        else:
                            print(f"Failed to go home: {result.get('error', 'Unknown error')}")
                    else:
                        print("Unknown command. Type 'quit' to exit.")
                        
                except KeyboardInterrupt:
                    break
                except Exception as e:
                    print(f"Error: {e}")
            
        except Exception as e:
            print(f"Demo failed: {e}")
        finally:
            self.stop_game()
            print("Demo ended.")


def main():
    """Main function for testing the integration."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Initialize integration
    yolo_weights = str(Path(__file__).parents[2] / "runs" / "detect" / "chess_v8_kaggle" / "weights" / "best.pt")
    
    integration = VisionMuJoCoIntegration(
        yolo_weights_path=yolo_weights,
        stockfish_skill=10,
        use_viewer=True
    )
    
    # Run interactive demo
    integration.run_interactive_demo()


if __name__ == "__main__":
    main()
