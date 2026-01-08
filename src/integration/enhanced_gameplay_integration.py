"""
Enhanced Gameplay Integration System

This module provides seamless integration between the vision pipeline and gameplay system:
- Real-time frame data communication
- Move detection and validation
- Fallback mechanisms for failed detections
- Game state synchronization
- Error handling and recovery
"""

import os
import sys
import json
import time
import logging
import threading
import queue
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime
import chess
import chess.pgn

# Add project paths
sys.path.append(str(Path(__file__).parent.parent))

# Import components
from vision.enhanced_vision_pipeline import EnhancedVisionPipeline
from chess_engine.stockfish_wrapper import StockfishWrapper
from integration.move_detection_system import MoveDetector, MoveCorrector

logger = logging.getLogger(__name__)


class EnhancedGameplayIntegration:
    """
    Enhanced integration system that connects vision pipeline with gameplay.
    """
    
    def __init__(self, 
                 yolo_weights_path: Optional[str] = None,
                 stockfish_skill: int = 10,
                 data_dir: str = "gameplay_data"):
        """
        Initialize the enhanced gameplay integration.
        
        Args:
            yolo_weights_path: Path to YOLO model weights
            stockfish_skill: Stockfish engine skill level
            data_dir: Directory for data exchange
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # File paths for communication
        self.frame_data_file = self.data_dir / "latest_frame_data.json"
        self.game_state_file = self.data_dir / "game_state.json"
        self.move_data_file = self.data_dir / "latest_move_data.json"
        
        # Initialize components
        self.vision_pipeline = EnhancedVisionPipeline(yolo_weights_path) if yolo_weights_path else None
        self.chess_engine = StockfishWrapper(skill_level=stockfish_skill)
        self.move_detector = MoveDetector(confidence_threshold=0.7)
        self.move_corrector = MoveCorrector()
        
        # Game state
        self.board = chess.Board()
        self.game_active = False
        self.user_color = None
        self.move_history = []
        self.last_detected_fen = None
        self.last_frame_timestamp = 0
        
        # State tracking
        self.consecutive_failures = 0
        self.fallback_active = False
        self.last_successful_detection = None
        
        # Statistics
        self.stats = {
            'frames_processed': 0,
            'moves_detected': 0,
            'moves_validated': 0,
            'fallback_activations': 0,
            'detection_errors': 0,
            'avg_processing_time': 0.0
        }
        
        # Start chess engine
        if not self.chess_engine.start_engine():
            raise RuntimeError("Failed to start chess engine")
        
        logger.info("Enhanced Gameplay Integration initialized")
    
    def start_game(self, user_color: str = 'white') -> bool:
        """
        Start a new chess game.
        
        Args:
            user_color: Color for human player ('white' or 'black')
            
        Returns:
            True if game started successfully
        """
        try:
            self.game_active = True
            self.user_color = user_color
            self.board = chess.Board()
            self.move_history = []
            self.last_detected_fen = self.board.fen()
            self.last_frame_timestamp = 0
            self.consecutive_failures = 0
            self.fallback_active = False
            
            # Reset statistics
            self.stats = {
                'frames_processed': 0,
                'moves_detected': 0,
                'moves_validated': 0,
                'fallback_activations': 0,
                'detection_errors': 0,
                'avg_processing_time': 0.0
            }
            
            # Save initial game state
            self._save_game_state()
            
            logger.info(f"Chess game started! User plays as {user_color}")
            
            # If user is black, Stockfish makes the first move
            if user_color == 'black':
                self._get_stockfish_move()
            
            return True
            
        except Exception as e:
            logger.error(f"Error starting game: {e}")
            return False
    
    def stop_game(self):
        """Stop the current chess game."""
        if self.game_active:
            self._save_game_end()
        
        self.game_active = False
        self.user_color = None
        self.move_history = []
        self.last_detected_fen = None
        self.last_frame_timestamp = 0
        
        logger.info("Chess game stopped")
    
    def process_frame_data(self, frame_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process frame data from the vision system.
        
        Args:
            frame_data: Frame data from vision system
            
        Returns:
            Processing results
        """
        start_time = time.time()
        
        results = {
            'success': False,
            'move_detected': False,
            'move_uci': None,
            'fen': None,
            'confidence': 0.0,
            'method_used': 'none',
            'fallback_active': False,
            'error_message': '',
            'processing_time': 0.0
        }
        
        try:
            # Auto-start game if not active
            if not self.game_active:
                logger.info("No active game, starting new game automatically...")
                if not self.start_game('white'):
                    results['error_message'] = "Failed to start game"
                    return results
            
            # Check if this is new data
            timestamp = frame_data.get('timestamp', 0)
            if timestamp <= self.last_frame_timestamp:
                results['error_message'] = "No new frame data"
                return results
            
            self.last_frame_timestamp = timestamp
            
            # Extract vision results
            vision_results = frame_data.get('vision_results', {})
            logger.info(f"Vision results: {vision_results}")
            
            # Check if we have valid vision results
            if not vision_results:
                results['error_message'] = "No vision results in frame data"
                logger.warning("No vision results in frame data")
                self.consecutive_failures += 1
                return results
            
            # Try fallback detection if vision processing failed
            if not vision_results.get('success', False):
                logger.info("Vision processing failed, attempting fallback detection...")
                try:
                    # Try to use fallback detection system
                    from src.vision.fallback_detection_system import FallbackDetectionSystem
                    fallback_system = FallbackDetectionSystem()
                    
                    # Create frame data for fallback detection
                    current_frame_data = {
                        'image': None,  # We don't have the image in this context
                        'corners': vision_results.get('corners'),
                        'detections': vision_results.get('detected_pieces', []),
                        'timestamp': timestamp
                    }
                    
                    # Try to detect movements using fallback
                    if hasattr(self, 'last_frame_data'):
                        fallback_result = fallback_system.detect_piece_movements(current_frame_data, self.last_frame_data)
                        if fallback_result['success'] and fallback_result['movements_detected']:
                            logger.info("Fallback detection successful, using detected movements")
                            # Update vision results with fallback data
                            vision_results['success'] = True
                            vision_results['method_used'] = 'fallback_detection'
                            vision_results['fallback_active'] = True
                            vision_results['confidence'] = 0.6
                        else:
                            error_msg = vision_results.get('error_message', 'Unknown vision error')
                            results['error_message'] = f"Vision processing failed: {error_msg}"
                            logger.warning(f"Vision processing failed: {error_msg}")
                            self.consecutive_failures += 1
                            return results
                    else:
                        error_msg = vision_results.get('error_message', 'Unknown vision error')
                        results['error_message'] = f"Vision processing failed: {error_msg}"
                        logger.warning(f"Vision processing failed: {error_msg}")
                        self.consecutive_failures += 1
                        return results
                except Exception as e:
                    error_msg = vision_results.get('error_message', 'Unknown vision error')
                    results['error_message'] = f"Vision processing failed: {error_msg}"
                    logger.warning(f"Vision processing failed: {error_msg}, fallback also failed: {e}")
                    self.consecutive_failures += 1
                    return results
            
            # Get detected FEN
            detected_fen = vision_results.get('fen')
            if not detected_fen:
                results['error_message'] = "No FEN detected"
                self.consecutive_failures += 1
                return results
            
            results['fen'] = detected_fen
            results['confidence'] = vision_results.get('confidence', 0.0)
            results['method_used'] = vision_results.get('method_used', 'unknown')
            results['fallback_active'] = vision_results.get('fallback_active', False)
            
            # Detect move if FEN changed
            if detected_fen != self.last_detected_fen:
                move_result = self._detect_and_validate_move(detected_fen)
                if move_result['success']:
                    results['move_detected'] = True
                    results['move_uci'] = move_result['move_uci']
                    self.last_detected_fen = detected_fen
                    self.stats['moves_detected'] += 1
                else:
                    results['error_message'] = move_result['error_message']
            
            # Update fallback state
            if results['fallback_active'] and not self.fallback_active:
                self.fallback_active = True
                self.stats['fallback_activations'] += 1
                logger.info("Fallback detection activated")
            elif not results['fallback_active'] and self.fallback_active:
                self.fallback_active = False
                logger.info("Fallback detection deactivated")
            
            results['success'] = True
            self.consecutive_failures = 0
            
        except Exception as e:
            logger.error(f"Error processing frame data: {e}")
            results['error_message'] = str(e)
            self.consecutive_failures += 1
            self.stats['detection_errors'] += 1
        
        finally:
            results['processing_time'] = time.time() - start_time
            self.stats['frames_processed'] += 1
            
            # Update average processing time
            if self.stats['frames_processed'] == 1:
                self.stats['avg_processing_time'] = results['processing_time']
            else:
                self.stats['avg_processing_time'] = (
                    (self.stats['avg_processing_time'] * (self.stats['frames_processed'] - 1) + 
                     results['processing_time']) / self.stats['frames_processed']
                )
        
        return results
    
    def _detect_and_validate_move(self, detected_fen: str) -> Dict[str, Any]:
        """
        Detect and validate a move from FEN change.
        
        Args:
            detected_fen: Detected FEN string
            
        Returns:
            Move detection results
        """
        try:
            # Use move detector to find the move
            move_info = self.move_detector.detect_move(detected_fen, self.last_detected_fen)
            
            if not move_info:
                return {
                    'success': False,
                    'error_message': "No move detected between positions"
                }
            
            # Validate the move
            is_valid, reason = self.move_detector.validate_move(move_info, self.board)
            
            if is_valid:
                # Execute the move
                move = chess.Move.from_uci(move_info['move_uci'])
                self.board.push(move)
                self.move_history.append(move_info['move_uci'])
                self.stats['moves_validated'] += 1
                
                # Save move data
                self._save_move_data(move_info)
                
                logger.info(f"Move detected and executed: {move_info['move_uci']}")
                
                return {
                    'success': True,
                    'move_uci': move_info['move_uci'],
                    'confidence': move_info['confidence']
                }
            else:
                # Try to correct the move
                corrected_move = self.move_corrector.correct_move(move_info, self.board)
                if corrected_move:
                    move = chess.Move.from_uci(corrected_move['move_uci'])
                    self.board.push(move)
                    self.move_history.append(corrected_move['move_uci'])
                    self.stats['moves_validated'] += 1
                    
                    logger.info(f"Move corrected and executed: {corrected_move['move_uci']}")
                    
                    return {
                        'success': True,
                        'move_uci': corrected_move['move_uci'],
                        'confidence': corrected_move['confidence']
                    }
                else:
                    return {
                        'success': False,
                        'error_message': f"Move validation failed: {reason}"
                    }
            
        except Exception as e:
            logger.error(f"Error detecting move: {e}")
            return {
                'success': False,
                'error_message': f"Move detection error: {e}"
            }
    
    def _get_stockfish_move(self) -> Optional[str]:
        """Get the best move from Stockfish."""
        try:
            if not self.game_active or self.board.is_game_over():
                return None
            
            logger.info("Getting Stockfish move...")
            
            best_move = self.chess_engine.get_best_move(self.board.fen(), time_limit=2.0)
            
            if best_move:
                # Execute the move
                move = chess.Move.from_uci(best_move)
                self.board.push(move)
                self.move_history.append(best_move)
                
                logger.info(f"Stockfish plays: {best_move}")
                return best_move
            else:
                logger.warning("Stockfish returned no move")
                return None
                
        except Exception as e:
            logger.error(f"Error getting Stockfish move: {e}")
            return None
    
    def _save_game_state(self):
        """Save current game state to file."""
        try:
            game_state = {
                'fen': self.board.fen(),
                'move_history': self.move_history,
                'user_color': self.user_color,
                'game_active': self.game_active,
                'last_detected_fen': self.last_detected_fen,
                'consecutive_failures': self.consecutive_failures,
                'fallback_active': self.fallback_active,
                'timestamp': time.time(),
                'stats': self.stats.copy()
            }
            
            with open(self.game_state_file, 'w') as f:
                json.dump(game_state, f, indent=2)
            
            logger.debug("Game state saved")
            
        except Exception as e:
            logger.error(f"Failed to save game state: {e}")
    
    def _save_move_data(self, move_info: Dict[str, Any]):
        """Save move data to file."""
        try:
            move_data = {
                'move_uci': move_info['move_uci'],
                'confidence': move_info['confidence'],
                'from_square': move_info['from_square'],
                'to_square': move_info['to_square'],
                'piece': str(move_info.get('piece', '')),
                'is_capture': move_info.get('is_capture', False),
                'is_castling': move_info.get('is_castling', False),
                'is_en_passant': move_info.get('is_en_passant', False),
                'is_promotion': move_info.get('is_promotion', False),
                'timestamp': move_info['timestamp'],
                'fen_before': move_info['fen_before'],
                'fen_after': move_info['fen_after']
            }
            
            with open(self.move_data_file, 'w') as f:
                json.dump(move_data, f, indent=2)
            
            logger.debug("Move data saved")
            
        except Exception as e:
            logger.error(f"Failed to save move data: {e}")
    
    def _save_game_end(self):
        """Save game end information."""
        try:
            game_state = {
                'fen': self.board.fen(),
                'move_history': self.move_history,
                'user_color': self.user_color,
                'game_active': False,
                'game_over': True,
                'result': self.board.result(),
                'is_checkmate': self.board.is_checkmate(),
                'is_stalemate': self.board.is_stalemate(),
                'is_insufficient_material': self.board.is_insufficient_material(),
                'is_fifty_moves': self.board.is_fifty_moves(),
                'is_repetition': self.board.is_repetition(),
                'timestamp': time.time(),
                'stats': self.stats.copy()
            }
            
            with open(self.game_state_file, 'w') as f:
                json.dump(game_state, f, indent=2)
            
            logger.info(f"Game ended. Final result: {self.board.result()}")
            
        except Exception as e:
            logger.error(f"Failed to save game end: {e}")
    
    def load_game_state(self) -> bool:
        """Load game state from file."""
        try:
            if not self.game_state_file.exists():
                return False
            
            with open(self.game_state_file, 'r') as f:
                game_state = json.load(f)
            
            # Restore game state
            self.board.set_fen(game_state['fen'])
            self.move_history = game_state.get('move_history', [])
            self.user_color = game_state.get('user_color')
            self.game_active = game_state.get('game_active', False)
            self.last_detected_fen = game_state.get('last_detected_fen')
            self.consecutive_failures = game_state.get('consecutive_failures', 0)
            self.fallback_active = game_state.get('fallback_active', False)
            self.stats = game_state.get('stats', self.stats)
            
            logger.info("Game state loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load game state: {e}")
            return False
    
    def get_game_status(self) -> Dict[str, Any]:
        """Get current game status."""
        return {
            'game_active': self.game_active,
            'user_color': self.user_color,
            'current_fen': self.board.fen(),
            'move_count': len(self.move_history),
            'last_move': self.move_history[-1] if self.move_history else None,
            'legal_moves': [move.uci() for move in self.board.legal_moves],
            'is_game_over': self.board.is_game_over(),
            'result': self.board.result() if self.board.is_game_over() else None,
            'consecutive_failures': self.consecutive_failures,
            'fallback_active': self.fallback_active,
            'stats': self.stats.copy()
        }
    
    def get_detection_statistics(self) -> Dict[str, Any]:
        """Get detection statistics."""
        stats = self.stats.copy()
        
        if stats['frames_processed'] > 0:
            stats['success_rate'] = stats['moves_validated'] / stats['frames_processed']
            stats['fallback_rate'] = stats['fallback_activations'] / stats['frames_processed']
        else:
            stats['success_rate'] = 0.0
            stats['fallback_rate'] = 0.0
        
        # Add move detector statistics
        move_stats = self.move_detector.get_move_statistics()
        stats.update(move_stats)
        
        return stats
    
    def reset_statistics(self):
        """Reset all statistics."""
        self.stats = {
            'frames_processed': 0,
            'moves_detected': 0,
            'moves_validated': 0,
            'fallback_activations': 0,
            'detection_errors': 0,
            'avg_processing_time': 0.0
        }
        self.move_detector.reset_statistics()
        logger.info("Statistics reset")


# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Test the enhanced gameplay integration
    print("Testing Enhanced Gameplay Integration...")
    
    # Create integration system
    integration = EnhancedGameplayIntegration()
    
    # Start a game
    if integration.start_game('white'):
        print("Game started successfully!")
        
        # Test with sample frame data
        sample_frame_data = {
            'timestamp': time.time(),
            'vision_results': {
                'success': True,
                'fen': 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1',
                'confidence': 0.8,
                'method_used': 'yolo_detection',
                'fallback_active': False
            }
        }
        
        # Process frame data
        results = integration.process_frame_data(sample_frame_data)
        print(f"Processing results: {results}")
        
        # Get game status
        status = integration.get_game_status()
        print(f"Game status: {status}")
        
        # Get statistics
        stats = integration.get_detection_statistics()
        print(f"Statistics: {stats}")
        
        # Stop game
        integration.stop_game()
        print("Game stopped")
    
    print("Enhanced gameplay integration test completed!")
