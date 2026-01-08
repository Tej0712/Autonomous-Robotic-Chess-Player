"""
Enhanced Chess Game Manager with Vision Integration

This module provides a complete chess game management system that integrates:
- Real-time vision processing for move detection
- Stockfish chess engine for move generation and validation
- Automatic game state synchronization
- Move validation and error handling
- Robot control integration
"""

import sys
import cv2
import numpy as np
import time
import logging
import threading
import queue
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple, Callable
from datetime import datetime

# Add project paths
sys.path.append(str(Path(__file__).parent.parent))

# Import chess components
import chess
from chess_engine.stockfish_wrapper import StockfishWrapper
from chess_engine.advanced_stockfish_wrapper import AdvancedStockfishWrapper

# Import vision components
from vision.hybrid_chess_detector import HybridChessDetector
from vision.chess_state_validator import ChessStateValidator
from vision.pipeline.fen_pipeline import fen_from_yolo

# Import simulation components
from simulation.enhanced_chess_robot.enhanced_chess_robot import EnhancedChessRobot

logger = logging.getLogger(__name__)

class EnhancedChessGameManager:
    """
    Enhanced chess game manager with complete vision integration.
    
    Features:
    - Real-time vision processing for move detection
    - Automatic FEN synchronization between vision and chess engine
    - Move validation and legal move checking
    - Robot move execution with vision verification
    - Game state management and move history
    - Error handling and recovery mechanisms
    """
    
    def __init__(self, 
                 yolo_weights_path: Optional[str] = None,
                 stockfish_skill: int = 10,
                 use_viewer: bool = True,
                 camera_id: int = 0,
                 enable_robot: bool = True):
        """
        Initialize the enhanced chess game manager.
        
        Args:
            yolo_weights_path: Path to trained YOLO model weights
            stockfish_skill: Stockfish engine skill level (0-20)
            use_viewer: Whether to use MuJoCo viewer
            camera_id: Camera device ID for live detection
            enable_robot: Whether to enable robot control
        """
        self.logger = logging.getLogger(__name__)
        self.camera_id = camera_id
        self.enable_robot = enable_robot
        
        # Initialize vision components
        self.vision_detector = HybridChessDetector(yolo_weights_path=yolo_weights_path)
        self.validator = ChessStateValidator()
        
        # Initialize chess engine
        self.chess_engine = AdvancedStockfishWrapper(skill_level=stockfish_skill)
        
        # Initialize robot if enabled
        self.robot = None
        if enable_robot:
            try:
                self.robot = EnhancedChessRobot(use_viewer=use_viewer)
                self.logger.info("Robot initialized successfully")
            except Exception as e:
                self.logger.warning(f"Failed to initialize robot: {e}")
                self.enable_robot = False
        
        # Game state management
        self.board = chess.Board()
        self.game_running = False
        self.current_fen = self.board.fen()
        self.previous_fen = None
        self.move_history = []
        self.last_move_time = 0
        
        # Vision processing state
        self.vision_enabled = False
        self.cap = None
        self.vision_thread = None
        self.processing_queue = queue.Queue(maxsize=10)
        self.running = False
        
        # Move detection state
        self.last_detected_fen = None
        self.move_detection_threshold = 0.8  # Confidence threshold for move detection
        self.fen_stability_count = 0
        self.fen_stability_threshold = 3  # Frames needed for stable FEN
        
        # Statistics
        self.stats = {
            'frames_processed': 0,
            'moves_detected': 0,
            'moves_validated': 0,
            'robot_moves_executed': 0,
            'vision_errors': 0,
            'processing_times': []
        }
        
        # Callbacks for external integration
        self.on_move_detected: Optional[Callable] = None
        self.on_game_state_changed: Optional[Callable] = None
        self.on_error: Optional[Callable] = None
        
        self.logger.info("Enhanced Chess Game Manager initialized")
    
    def start_game(self, player_color: str = 'black') -> bool:
        """
        Start a new chess game.
        
        Args:
            player_color: Color for human player ('white' or 'black')
            
        Returns:
            bool: True if game started successfully
        """
        try:
            self.logger.info(f"Starting new chess game - Human: {player_color}")
            
            # Initialize chess engine
            if not self.chess_engine.start_engine():
                raise RuntimeError("Failed to start chess engine")
            
            # Reset game state
            self.board = chess.Board()
            self.current_fen = self.board.fen()
            self.previous_fen = None
            self.move_history = []
            self.game_running = True
            
            # Reset robot if enabled
            if self.enable_robot and self.robot:
                self.robot.reset_robot()
            
            # Initialize vision if camera is available
            if self.initialize_camera():
                self.start_vision_processing()
            
            self.logger.info("Game started successfully!")
            self._notify_game_state_changed("game_started")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to start game: {e}")
            self._notify_error(f"Game start failed: {e}")
            return False
    
    def initialize_camera(self) -> bool:
        """Initialize camera for vision processing."""
        try:
            from vision.camera_utils import initialize_camera_robust
            
            self.cap = initialize_camera_robust(self.camera_id)
            if self.cap is None:
                self.logger.warning("Failed to open camera")
                return False
            
            self.logger.info("Camera initialized successfully")
            return True
            
        except Exception as e:
            self.logger.warning(f"Camera initialization failed: {e}")
            return False
    
    def start_vision_processing(self):
        """Start real-time vision processing thread."""
        if not self.cap or not self.cap.isOpened():
            self.logger.warning("Camera not available for vision processing")
            return
        
        self.vision_enabled = True
        self.running = True
        self.vision_thread = threading.Thread(target=self._vision_processing_loop, daemon=True)
        self.vision_thread.start()
        self.logger.info("Vision processing started")
    
    def stop_vision_processing(self):
        """Stop vision processing thread."""
        self.running = False
        self.vision_enabled = False
        
        if self.vision_thread and self.vision_thread.is_alive():
            self.vision_thread.join(timeout=2.0)
        
        if self.cap:
            self.cap.release()
        
        self.logger.info("Vision processing stopped")
    
    def _vision_processing_loop(self):
        """Main vision processing loop."""
        self.logger.info("Vision processing loop started")
        
        while self.running and self.game_running:
            try:
                ret, frame = self.cap.read()
                if not ret:
                    self.logger.warning("Failed to read frame from camera")
                    time.sleep(0.1)
                    continue
                
                start_time = time.time()
                
                # Process frame through vision pipeline
                results = self.vision_detector.process_image(frame)
                
                processing_time = time.time() - start_time
                self.stats['processing_times'].append(processing_time)
                self.stats['frames_processed'] += 1
                
                # Keep only recent processing times
                if len(self.stats['processing_times']) > 100:
                    self.stats['processing_times'] = self.stats['processing_times'][-50:]
                
                if results['success']:
                    detected_fen = results.get('fen')
                    if detected_fen and detected_fen != self.last_detected_fen:
                        self._process_detected_fen(detected_fen, results)
                        self.last_detected_fen = detected_fen
                
                # Add delay to prevent excessive CPU usage - process every 3 seconds
                time.sleep(3.0)  # Process every 3 seconds
                
            except Exception as e:
                self.logger.error(f"Vision processing error: {e}")
                self.stats['vision_errors'] += 1
                time.sleep(0.1)
        
        self.logger.info("Vision processing loop ended")
    
    def _process_detected_fen(self, detected_fen: str, vision_results: Dict):
        """
        Process detected FEN and check for moves.
        
        Args:
            detected_fen: FEN string detected by vision
            vision_results: Complete vision processing results
        """
        try:
            # Validate detected FEN
            validation_results = self.validator.validate_and_correct_detections(
                vision_results.get('piece_detections', [])
            )
            
            corrected_fen = validation_results.get('corrected_fen', detected_fen)
            confidence = validation_results.get('confidence', 0.0)
            
            # Check if this represents a move
            if corrected_fen != self.current_fen:
                # Check FEN stability
                if corrected_fen == self.previous_fen:
                    self.fen_stability_count += 1
                else:
                    self.fen_stability_count = 1
                    self.previous_fen = corrected_fen
                
                # If FEN is stable and confidence is high, process as move
                if (self.fen_stability_count >= self.fen_stability_threshold and 
                    confidence >= self.move_detection_threshold):
                    
                    self._detect_and_validate_move(corrected_fen, confidence)
                    self.fen_stability_count = 0  # Reset counter
            
        except Exception as e:
            self.logger.error(f"Error processing detected FEN: {e}")
    
    def _detect_and_validate_move(self, detected_fen: str, confidence: float):
        """
        Detect and validate a move from FEN change.
        
        Args:
            detected_fen: Detected FEN string
            confidence: Detection confidence
        """
        try:
            # Create temporary board with detected FEN
            temp_board = chess.Board(detected_fen)
            
            # Find the move that leads to this position
            move_found = None
            for move in self.board.legal_moves:
                test_board = self.board.copy()
                test_board.push(move)
                
                if test_board.board_fen() == temp_board.board_fen():
                    move_found = move
                    break
            
            if move_found:
                self.logger.info(f"Move detected: {move_found.uci()} (confidence: {confidence:.2f})")
                
                # Validate move
                if self._validate_move(move_found):
                    self._execute_move(move_found, "vision_detected")
                    self.stats['moves_detected'] += 1
                else:
                    self.logger.warning(f"Detected move {move_found.uci()} failed validation")
            else:
                self.logger.warning("No legal move found for detected position")
                # Possible board state mismatch - resync
                self._resync_board_state(detected_fen)
                
        except Exception as e:
            self.logger.error(f"Error detecting move: {e}")
    
    def _validate_move(self, move: chess.Move) -> bool:
        """
        Validate a move for legality and game rules.
        
        Args:
            move: Chess move to validate
            
        Returns:
            bool: True if move is valid
        """
        try:
            # Check if move is legal
            if move not in self.board.legal_moves:
                self.logger.warning(f"Move {move.uci()} is not legal")
                return False
            
            # Additional validation can be added here
            # (e.g., check for obvious blunders, etc.)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Move validation error: {e}")
            return False
    
    def _execute_move(self, move: chess.Move, source: str = "unknown"):
        """
        Execute a move on the board and update game state.
        
        Args:
            move: Chess move to execute
            source: Source of the move (e.g., "vision_detected", "robot", "human")
        """
        try:
            # Execute move on board
            self.board.push(move)
            self.current_fen = self.board.fen()
            self.last_move_time = time.time()
            
            # Record move in history
            move_record = {
                'move': move.uci(),
                'fen': self.current_fen,
                'source': source,
                'timestamp': datetime.now().isoformat(),
                'turn': 'white' if self.board.turn == chess.BLACK else 'black'
            }
            self.move_history.append(move_record)
            
            self.logger.info(f"Move executed: {move.uci()} ({source})")
            self.stats['moves_validated'] += 1
            
            # Notify callbacks
            self._notify_move_detected(move_record)
            self._notify_game_state_changed("move_executed")
            
            # Check game status
            self._check_game_status()
            
        except Exception as e:
            self.logger.error(f"Error executing move: {e}")
            self._notify_error(f"Move execution failed: {e}")
    
    def _resync_board_state(self, detected_fen: str):
        """
        Resynchronize board state with detected FEN.
        
        Args:
            detected_fen: Detected FEN string
        """
        try:
            self.logger.warning("Resynchronizing board state with vision")
            
            # Create new board with detected FEN
            new_board = chess.Board(detected_fen)
            self.board = new_board
            self.current_fen = detected_fen
            
            self.logger.info("Board state resynchronized")
            self._notify_game_state_changed("board_resynced")
            
        except Exception as e:
            self.logger.error(f"Error resynchronizing board state: {e}")
    
    def get_robot_move(self) -> Optional[chess.Move]:
        """
        Get the best move from Stockfish for the robot.
        
        Returns:
            Optional[chess.Move]: Best move or None if no move available
        """
        try:
            if not self.game_running or self.board.is_game_over():
                return None
            
            # Get best move from engine
            best_move = self.chess_engine.get_best_move(self.board, time_limit=2.0)
            
            if best_move:
                if best_move in self.board.legal_moves:
                    return best_move
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error getting robot move: {e}")
            return None
    
    def execute_robot_move(self) -> bool:
        """
        Execute the robot's move.
        
        Returns:
            bool: True if move executed successfully
        """
        try:
            # Get robot move
            move = self.get_robot_move()
            if not move:
                self.logger.warning("No robot move available")
                return False
            
            self.logger.info(f"Robot playing: {move.uci()}")
            
            # Execute move on board
            self._execute_move(move, "robot")
            
            # Execute robot movement if enabled
            if self.enable_robot and self.robot:
                success = self._execute_robot_movement(move)
                if success:
                    self.stats['robot_moves_executed'] += 1
                else:
                    self.logger.warning("Robot movement execution failed")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error executing robot move: {e}")
            return False
    
    def _execute_robot_movement(self, move: chess.Move) -> bool:
        """
        Execute physical robot movement.
        
        Args:
            move: Chess move to execute
            
        Returns:
            bool: True if movement successful
        """
        try:
            if not self.robot:
                return False
            
            from_square = chess.square_name(move.from_square)
            to_square = chess.square_name(move.to_square)
            
            # Execute pick and place
            success = self.robot.execute_chess_move(move.uci())
            
            if success:
                self.logger.info(f"Robot movement completed: {from_square} -> {to_square}")
            else:
                self.logger.error(f"Robot movement failed: {from_square} -> {to_square}")
            
            return success
            
        except Exception as e:
            self.logger.error(f"Robot movement error: {e}")
            return False
    
    def _check_game_status(self):
        """Check and handle game status changes."""
        try:
            if self.board.is_checkmate():
                winner = "Black" if self.board.turn else "White"
                self.logger.info(f"Checkmate! {winner} wins!")
                self.game_running = False
                self._notify_game_state_changed("checkmate")
                
            elif self.board.is_stalemate():
                self.logger.info("Stalemate! Game is a draw.")
                self.game_running = False
                self._notify_game_state_changed("stalemate")
                
            elif self.board.is_insufficient_material():
                self.logger.info("Draw by insufficient material.")
                self.game_running = False
                self._notify_game_state_changed("insufficient_material")
                
            elif self.board.is_check():
                self.logger.info("Check!")
                self._notify_game_state_changed("check")
                
        except Exception as e:
            self.logger.error(f"Error checking game status: {e}")
    
    def stop_game(self):
        """Stop the current game."""
        self.logger.info("Stopping game...")
        
        self.game_running = False
        self.stop_vision_processing()
        
        if self.chess_engine:
            self.chess_engine.stop_engine()
        
        if self.robot:
            self.robot.close_viewer()
        
        self._notify_game_state_changed("game_stopped")
        self.logger.info("Game stopped")
    
    def get_game_state(self) -> Dict[str, Any]:
        """
        Get current game state information.
        
        Returns:
            Dict containing game state information
        """
        return {
            'fen': self.current_fen,
            'turn': 'white' if self.board.turn else 'black',
            'game_running': self.game_running,
            'move_count': len(self.move_history),
            'last_move': self.move_history[-1] if self.move_history else None,
            'legal_moves': [move.uci() for move in self.board.legal_moves],
            'game_status': self._get_game_status(),
            'stats': self.stats.copy(),
            'vision_enabled': self.vision_enabled
        }
    
    def _get_game_status(self) -> str:
        """Get current game status."""
        if self.board.is_checkmate():
            return "checkmate"
        elif self.board.is_stalemate():
            return "stalemate"
        elif self.board.is_insufficient_material():
            return "insufficient_material"
        elif self.board.is_check():
            return "check"
        else:
            return "ongoing"
    
    def set_callbacks(self, 
                     on_move_detected: Optional[Callable] = None,
                     on_game_state_changed: Optional[Callable] = None,
                     on_error: Optional[Callable] = None):
        """
        Set callback functions for external integration.
        
        Args:
            on_move_detected: Called when a move is detected
            on_game_state_changed: Called when game state changes
            on_error: Called when an error occurs
        """
        self.on_move_detected = on_move_detected
        self.on_game_state_changed = on_game_state_changed
        self.on_error = on_error
    
    def _notify_move_detected(self, move_record: Dict):
        """Notify callback about detected move."""
        if self.on_move_detected:
            try:
                self.on_move_detected(move_record)
            except Exception as e:
                self.logger.error(f"Error in move detected callback: {e}")
    
    def _notify_game_state_changed(self, event: str):
        """Notify callback about game state change."""
        if self.on_game_state_changed:
            try:
                self.on_game_state_changed(event, self.get_game_state())
            except Exception as e:
                self.logger.error(f"Error in game state changed callback: {e}")
    
    def _notify_error(self, error_message: str):
        """Notify callback about error."""
        if self.on_error:
            try:
                self.on_error(error_message)
            except Exception as e:
                self.logger.error(f"Error in error callback: {e}")


# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    def on_move_detected(move_record):
        print(f"Move detected: {move_record['move']} ({move_record['source']})")
    
    def on_game_state_changed(event, game_state):
        print(f"Game state changed: {event}")
        if event == "move_executed":
            print(f"  Current FEN: {game_state['fen']}")
            print(f"  Turn: {game_state['turn']}")
    
    def on_error(error_message):
        print(f"Error: {error_message}")
    
    # Test the enhanced game manager
    try:
        print("Testing Enhanced Chess Game Manager...")
        
        # Initialize with callbacks
        game_manager = EnhancedChessGameManager(
            stockfish_skill=5,
            use_viewer=True,
            enable_robot=False  # Disable robot for testing
        )
        
        game_manager.set_callbacks(
            on_move_detected=on_move_detected,
            on_game_state_changed=on_game_state_changed,
            on_error=on_error
        )
        
        # Start game
        if game_manager.start_game():
            print("Game started successfully!")
            
            # Play a few robot moves
            for i in range(3):
                if not game_manager.game_running:
                    break
                
                print(f"\nRobot move {i+1}:")
                if game_manager.execute_robot_move():
                    state = game_manager.get_game_state()
                    print(f"  Move executed. Turn: {state['turn']}")
                    print(f"  FEN: {state['fen']}")
                else:
                    print("  Failed to execute robot move")
                    break
                
                time.sleep(1)
            
            # Stop game
            game_manager.stop_game()
            print("Game completed!")
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
