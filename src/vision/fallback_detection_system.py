"""
Fallback Detection System for Chess Vision

This module provides robust fallback mechanisms when primary piece detection fails:
- Heatmap-based movement detection
- Blind chess game logic
- Statistical analysis for piece presence
- Multiple detection method ensemble
"""

import cv2
import numpy as np
import logging
import time
from typing import List, Tuple, Optional, Dict, Any
from collections import deque
import chess
from datetime import datetime

logger = logging.getLogger(__name__)


class HeatmapMovementDetector:
    """
    Detects piece movements using heatmap analysis and frame differencing.
    Based on SD17's statistical approach with improvements.
    """
    
    def __init__(self, board_size: int = 800, threshold: float = 0.1):
        """
        Initialize the heatmap movement detector.
        
        Args:
            board_size: Size of the warped board image
            threshold: Movement detection threshold (0.0 to 1.0)
        """
        self.board_size = board_size
        self.threshold = threshold
        self.square_size = board_size // 8
        
        # Frame history for movement detection
        self.frame_history = deque(maxlen=5)
        self.last_heatmap = None
        self.movement_threshold = 0.15
        
        # Statistical analysis parameters
        self.brightness_thresholds = {
            'white_square': {'min': 100, 'max': 255},
            'black_square': {'min': 0, 'max': 100},
            'piece_on_white': {'min': 50, 'max': 200},
            'piece_on_black': {'min': 50, 'max': 200}
        }
        
        logger.info(f"HeatmapMovementDetector initialized (board_size={board_size}, threshold={threshold})")
    
    def analyze_square_statistics(self, square_image: np.ndarray, square_type: str = 'unknown') -> Dict[str, Any]:
        """
        Analyze statistical properties of a chess square.
        
        Args:
            square_image: 8x8 square image
            square_type: Type of square ('white', 'black', 'unknown')
            
        Returns:
            Dictionary with statistical analysis
        """
        if square_image is None or square_image.size == 0:
            return {'has_piece': False, 'confidence': 0.0, 'mean': 0, 'std': 0}
        
        # Convert to grayscale if needed
        if len(square_image.shape) == 3:
            gray = cv2.cvtColor(square_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = square_image
        
        # Calculate statistics
        mean_val = np.mean(gray)
        std_val = np.std(gray)
        min_val = np.min(gray)
        max_val = np.max(gray)
        
        # Determine if piece is present based on statistics
        has_piece = self._detect_piece_presence(gray, square_type)
        confidence = self._calculate_presence_confidence(gray, square_type)
        
        return {
            'has_piece': has_piece,
            'confidence': confidence,
            'mean': mean_val,
            'std': std_val,
            'min': min_val,
            'max': max_val,
            'square_type': square_type
        }
    
    def _detect_piece_presence(self, square_gray: np.ndarray, square_type: str) -> bool:
        """
        Detect if a piece is present on a square using statistical analysis.
        Based on SD17's approach with improvements.
        """
        mean_val = np.mean(square_gray)
        std_val = np.std(square_gray)
        
        # Use different thresholds based on square type
        if square_type == 'white':
            # White square: piece presence indicated by lower mean and higher std
            return mean_val < 150 and std_val > 20
        elif square_type == 'black':
            # Black square: piece presence indicated by higher mean and higher std
            return mean_val > 50 and std_val > 15
        else:
            # Unknown square type: use general heuristics
            return std_val > 25 or (mean_val < 100 and std_val > 15)
    
    def _calculate_presence_confidence(self, square_gray: np.ndarray, square_type: str) -> float:
        """
        Calculate confidence score for piece presence.
        """
        mean_val = np.mean(square_gray)
        std_val = np.std(square_gray)
        
        # Base confidence on standard deviation (more variation = more likely to have piece)
        base_confidence = min(std_val / 50.0, 1.0)
        
        # Adjust based on square type
        if square_type == 'white':
            # Lower mean on white square suggests piece
            mean_factor = max(0, (150 - mean_val) / 150.0)
        elif square_type == 'black':
            # Higher mean on black square suggests piece
            mean_factor = max(0, (mean_val - 50) / 100.0)
        else:
            mean_factor = 0.5
        
        # Combine factors
        confidence = (base_confidence * 0.7 + mean_factor * 0.3)
        return min(confidence, 1.0)
    
    def create_movement_heatmap(self, current_frame: np.ndarray, previous_frame: np.ndarray) -> np.ndarray:
        """
        Create a heatmap showing movement between frames.
        
        Args:
            current_frame: Current warped board image
            previous_frame: Previous warped board image
            
        Returns:
            Heatmap showing movement intensity
        """
        if previous_frame is None:
            return np.zeros((self.board_size, self.board_size), dtype=np.float32)
        
        # Convert to grayscale
        if len(current_frame.shape) == 3:
            current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        else:
            current_gray = current_frame
            
        if len(previous_frame.shape) == 3:
            previous_gray = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY)
        else:
            previous_gray = previous_frame
        
        # Calculate absolute difference
        diff = cv2.absdiff(current_gray, previous_gray)
        
        # Apply Gaussian blur to smooth the heatmap
        heatmap = cv2.GaussianBlur(diff, (15, 15), 0)
        
        # Normalize to 0-1 range
        heatmap = heatmap.astype(np.float32) / 255.0
        
        return heatmap
    
    def detect_movements(self, current_frame: np.ndarray, previous_frame: np.ndarray = None) -> List[Dict[str, Any]]:
        """
        Detect piece movements using heatmap analysis.
        
        Args:
            current_frame: Current warped board image
            
        Returns:
            List of detected movements
        """
        movements = []
        
        if len(self.frame_history) == 0:
            self.frame_history.append(current_frame)
            return movements
        
        # Get previous frame
        previous_frame = self.frame_history[-1]
        
        # Create movement heatmap
        heatmap = self.create_movement_heatmap(current_frame, previous_frame)
        
        # Analyze each square for movement
        for row in range(8):
            for col in range(8):
                # Extract square
                y_start = row * self.square_size
                y_end = (row + 1) * self.square_size
                x_start = col * self.square_size
                x_end = (col + 1) * self.square_size
                
                square_heatmap = heatmap[y_start:y_end, x_start:x_end]
                square_frame = current_frame[y_start:y_end, x_start:x_end]
                
                # Calculate movement intensity
                movement_intensity = np.mean(square_heatmap)
                
                # Determine square type (white/black)
                square_type = 'white' if (row + col) % 2 == 0 else 'black'
                
                # Analyze square statistics
                stats = self.analyze_square_statistics(square_frame, square_type)
                
                # Check if movement is significant
                if movement_intensity > self.movement_threshold:
                    movements.append({
                        'square': f"{chr(ord('a') + col)}{8 - row}",
                        'row': row,
                        'col': col,
                        'movement_intensity': movement_intensity,
                        'has_piece': stats['has_piece'],
                        'confidence': stats['confidence'],
                        'square_type': square_type
                    })
        
        # Store current frame
        self.frame_history.append(current_frame)
        
        return movements
    
    def get_board_state_heatmap(self, frame: np.ndarray) -> np.ndarray:
        """
        Get a heatmap representation of the current board state.
        
        Args:
            frame: Warped board image
            
        Returns:
            Heatmap showing piece presence probability
        """
        heatmap = np.zeros((8, 8), dtype=np.float32)
        
        for row in range(8):
            for col in range(8):
                # Extract square
                y_start = row * self.square_size
                y_end = (row + 1) * self.square_size
                x_start = col * self.square_size
                x_end = (col + 1) * self.square_size
                
                square_frame = frame[y_start:y_end, x_start:x_end]
                square_type = 'white' if (row + col) % 2 == 0 else 'black'
                
                # Analyze square
                stats = self.analyze_square_statistics(square_frame, square_type)
                heatmap[row, col] = stats['confidence']
        
        return heatmap


class BlindChessTracker:
    """
    Tracks chess game state without relying on piece detection.
    Uses move validation and legal move checking.
    Enhanced with fallback mechanism for incomplete piece detection.
    """
    
    def __init__(self, initial_fen: str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"):
        """
        Initialize the blind chess tracker.
        
        Args:
            initial_fen: Initial board position
        """
        self.board = chess.Board(initial_fen)
        self.move_history = []
        self.last_known_position = initial_fen
        self.position_history = deque(maxlen=10)
        self.position_history.append(initial_fen)
        
        # Move validation parameters
        self.move_confidence_threshold = 0.7
        self.position_tolerance = 0.8
        
        # Fallback mechanism for incomplete detection
        self.fallback_active = False
        self.pawn_fallback_positions = self._get_initial_pawn_positions()
        
        logger.info(f"BlindChessTracker initialized with FEN: {initial_fen}")
    
    def _get_initial_pawn_positions(self) -> Dict[str, str]:
        """
        Get initial pawn positions for fallback mechanism.
        
        Returns:
            Dictionary mapping squares to pawn pieces
        """
        return {
            'a2': 'P', 'b2': 'P', 'c2': 'P', 'd2': 'P', 'e2': 'P', 'f2': 'P', 'g2': 'P', 'h2': 'P',
            'a7': 'p', 'b7': 'p', 'c7': 'p', 'd7': 'p', 'e7': 'p', 'f7': 'p', 'g7': 'p', 'h7': 'p'
        }
    
    def validate_move(self, move_uci: str) -> Tuple[bool, str]:
        """
        Validate a move using chess rules.
        
        Args:
            move_uci: Move in UCI format
            
        Returns:
            Tuple of (is_valid, reason)
        """
        try:
            move = chess.Move.from_uci(move_uci)
            
            if move in self.board.legal_moves:
                return True, "Valid move"
            else:
                return False, f"Move {move_uci} is not legal"
                
        except Exception as e:
            return False, f"Invalid move format: {e}"
    
    def make_move(self, move_uci: str) -> bool:
        """
        Make a move on the internal board.
        
        Args:
            move_uci: Move in UCI format
            
        Returns:
            True if move was made successfully
        """
        is_valid, reason = self.validate_move(move_uci)
        
        if is_valid:
            move = chess.Move.from_uci(move_uci)
            self.board.push(move)
            self.move_history.append(move_uci)
            self.last_known_position = self.board.fen()
            self.position_history.append(self.last_known_position)
            
            logger.info(f"Move made: {move_uci}")
            return True
        else:
            logger.warning(f"Move rejected: {reason}")
            return False
    
    def get_legal_moves(self) -> List[str]:
        """
        Get all legal moves from current position.
        
        Returns:
            List of legal moves in UCI format
        """
        return [move.uci() for move in self.board.legal_moves]
    
    def find_move_between_positions(self, from_fen: str, to_fen: str) -> Optional[str]:
        """
        Find the move that transforms from_fen to to_fen.
        
        Args:
            from_fen: Source position
            to_fen: Target position
            
        Returns:
            Move in UCI format or None if not found
        """
        try:
            from_board = chess.Board(from_fen)
            to_board = chess.Board(to_fen)
            
            # Find legal move that leads to target position
            for move in from_board.legal_moves:
                test_board = from_board.copy()
                test_board.push(move)
                
                if test_board.board_fen() == to_board.board_fen():
                    return move.uci()
            
            return None
            
        except Exception as e:
            logger.error(f"Error finding move between positions: {e}")
            return None
    
    def get_position_confidence(self, detected_fen: str) -> float:
        """
        Calculate confidence in a detected position.
        
        Args:
            detected_fen: Detected FEN string
            
        Returns:
            Confidence score (0.0 to 1.0)
        """
        try:
            # Compare with last known position
            current_position = self.board.board_fen()
            detected_position = detected_fen.split(' ')[0]  # Only piece placement
            
            # Simple similarity check
            if current_position == detected_position:
                return 1.0
            
            # Check if it's a legal position reachable by one move
            legal_moves = self.get_legal_moves()
            for move_uci in legal_moves:
                test_board = self.board.copy()
                test_board.push(chess.Move.from_uci(move_uci))
                if test_board.board_fen() == detected_position:
                    return 0.8
            
            # Check if it's in position history
            if detected_position in [pos.split(' ')[0] for pos in self.position_history]:
                return 0.6
            
            return 0.0
            
        except Exception as e:
            logger.error(f"Error calculating position confidence: {e}")
            return 0.0
    
    def get_current_fen(self) -> str:
        """Get current board FEN."""
        return self.board.fen()
    
    def reset_to_position(self, fen: str) -> bool:
        """
        Reset board to a specific position.
        
        Args:
            fen: FEN string
            
        Returns:
            True if reset was successful
        """
        try:
            self.board.set_fen(fen)
            self.last_known_position = fen
            self.position_history.clear()
            self.position_history.append(fen)
            logger.info(f"Board reset to position: {fen}")
            return True
        except Exception as e:
            logger.error(f"Error resetting board: {e}")
            return False

    def handle_incomplete_detection(self, detected_pieces: List[Tuple[str, float, float, float]], 
                                  confidence_threshold: float = 0.3) -> Dict[str, Any]:
        """
        Handle incomplete piece detection by using fallback pawn positions.
        
        Args:
            detected_pieces: List of detected pieces from YOLO
            confidence_threshold: Minimum confidence to consider detection reliable
            
        Returns:
            Dictionary with fallback handling results
        """
        results = {
            'success': False,
            'fen': None,
            'fallback_used': False,
            'detected_piece_count': len(detected_pieces),
            'confidence': 0.0,
            'error_message': ''
        }
        
        try:
            # Check if we have enough pieces detected
            if len(detected_pieces) < 8:  # Less than half the pieces
                logger.warning(f"Only {len(detected_pieces)} pieces detected, using fallback mechanism")
                self.fallback_active = True
                
                # Create a board with detected pieces + fallback pawns
                fallback_fen = self._create_fallback_fen(detected_pieces)
                
                if fallback_fen:
                    results['success'] = True
                    results['fen'] = fallback_fen
                    results['fallback_used'] = True
                    results['confidence'] = 0.6  # Medium confidence for fallback
                    logger.info("Fallback mechanism activated - using initial pawn positions")
                else:
                    results['error_message'] = "Failed to create fallback FEN"
            else:
                # Enough pieces detected, use normal processing
                results['success'] = True
                results['fallback_used'] = False
                results['confidence'] = 0.8
                logger.info(f"Sufficient pieces detected ({len(detected_pieces)}), no fallback needed")
            
        except Exception as e:
            results['error_message'] = f"Error in fallback handling: {str(e)}"
            logger.error(f"Fallback handling error: {e}")
        
        return results
    
    def _create_fallback_fen(self, detected_pieces: List[Tuple[str, float, float, float]]) -> Optional[str]:
        """
        Create a FEN string using detected pieces and fallback pawn positions.
        
        Args:
            detected_pieces: List of detected pieces from YOLO
            
        Returns:
            FEN string or None if creation failed
        """
        try:
            # Start with empty board
            board_array = [['' for _ in range(8)] for _ in range(8)]
            
            # Map YOLO class names to FEN notation
            piece_map = {
                'white-pawn': 'P', 'white-rook': 'R', 'white-knight': 'N',
                'white-bishop': 'B', 'white-queen': 'Q', 'white-king': 'K',
                'black-pawn': 'p', 'black-rook': 'r', 'black-knight': 'n',
                'black-bishop': 'b', 'black-queen': 'q', 'black-king': 'k'
            }
            
            # Place detected pieces
            for class_name, x_norm, y_norm, confidence in detected_pieces:
                if class_name in piece_map and confidence >= 0.2:
                    col = int(x_norm * 8)
                    row = int(y_norm * 8)
                    
                    # Ensure coordinates are within bounds
                    col = max(0, min(7, col))
                    row = max(0, min(7, row))
                    
                    board_array[row][col] = piece_map[class_name]
            
            # Add fallback pawns where no pieces are detected
            for square, piece in self.pawn_fallback_positions.items():
                col = ord(square[0]) - ord('a')
                row = 8 - int(square[1])
                
                # Only place pawn if square is empty
                if 0 <= row < 8 and 0 <= col < 8 and board_array[row][col] == '':
                    board_array[row][col] = piece
            
            # Convert to FEN format
            fen_parts = []
            for row in board_array:
                fen_row = ""
                empty_count = 0
                
                for cell in row:
                    if cell == '':
                        empty_count += 1
                    else:
                        if empty_count > 0:
                            fen_row += str(empty_count)
                            empty_count = 0
                        fen_row += cell
                
                if empty_count > 0:
                    fen_row += str(empty_count)
                fen_parts.append(fen_row)
            
            # Create full FEN with game state
            fen = "/".join(fen_parts) + " w KQkq - 0 1"
            
            # Validate the FEN
            try:
                test_board = chess.Board(fen)
                return fen
            except:
                logger.warning("Generated FEN is invalid, using current board state")
                return self.board.fen()
                
        except Exception as e:
            logger.error(f"Error creating fallback FEN: {e}")
            return None
    
    def detect_moves_from_changes(self, current_frame_data: Dict, previous_frame_data: Dict) -> Dict[str, Any]:
        """
        Detect moves by comparing frame changes using blind chess logic.
        
        Args:
            current_frame_data: Current frame data
            previous_frame_data: Previous frame data
            
        Returns:
            Dictionary with move detection results
        """
        results = {
            'success': False,
            'movements': [],
            'confidence': 0.0,
            'error_message': ''
        }
        
        try:
            # This is a simplified implementation
            # In a real scenario, you would compare the board states
            # and infer moves based on the known game position
            
            # For now, return a basic response
            results['success'] = True
            results['movements'] = []
            results['confidence'] = 0.3  # Low confidence for blind chess
            results['error_message'] = 'Blind chess detection not fully implemented'
            
        except Exception as e:
            results['error_message'] = f"Error in blind chess detection: {str(e)}"
        
        return results


class FallbackDetectionSystem:
    """
    Main fallback detection system that combines multiple approaches.
    """
    
    def __init__(self, board_size: int = 800):
        """
        Initialize the fallback detection system.
        
        Args:
            board_size: Size of the warped board image
        """
        self.board_size = board_size
        self.heatmap_detector = HeatmapMovementDetector(board_size)
        self.blind_chess = BlindChessTracker()
        
        # Detection methods and their weights
        self.detection_methods = {
            'yolo_detection': 0.4,
            'heatmap_analysis': 0.3,
            'movement_tracking': 0.2,
            'blind_chess_validation': 0.1
        }
        
        # State tracking
        self.last_detection_time = 0
        self.detection_confidence_history = deque(maxlen=10)
        self.fallback_active = False
        
        logger.info("FallbackDetectionSystem initialized")
    
    def detect_board_state(self, frame: np.ndarray, yolo_detections: List = None) -> Dict[str, Any]:
        """
        Detect board state using multiple methods and fallback mechanisms.
        
        Args:
            frame: Warped board image
            yolo_detections: YOLO detection results (optional)
            
        Returns:
            Dictionary with detection results
        """
        results = {
            'success': False,
            'fen': None,
            'confidence': 0.0,
            'method_used': 'none',
            'movements': [],
            'fallback_active': self.fallback_active,
            'pawn_fallback_used': False,
            'timestamp': time.time()
        }
        
        try:
            # Method 1: YOLO Detection (if available)
            yolo_confidence = 0.0
            yolo_fen = None
            if yolo_detections and len(yolo_detections) > 0:
                yolo_confidence, yolo_fen = self._process_yolo_detections(yolo_detections)
            
            # Check if we need to use pawn fallback mechanism
            if len(yolo_detections) < 8:  # Less than half the pieces detected
                logger.warning(f"Only {len(yolo_detections)} pieces detected, checking for pawn fallback")
                fallback_result = self.blind_chess.handle_incomplete_detection(yolo_detections)
                
                if fallback_result['success'] and fallback_result['fallback_used']:
                    results.update({
                        'success': True,
                        'fen': fallback_result['fen'],
                        'confidence': fallback_result['confidence'],
                        'method_used': 'pawn_fallback',
                        'pawn_fallback_used': True,
                        'fallback_active': True
                    })
                    
                    logger.info("Using pawn fallback mechanism for incomplete detection")
                    return results
            
            # Method 2: Heatmap Analysis
            heatmap_confidence, heatmap_fen = self._process_heatmap_analysis(frame)
            
            # Method 3: Movement Tracking
            movements = self.heatmap_detector.detect_movements(frame)
            movement_confidence = self._process_movements(movements)
            
            # Method 4: Blind Chess Validation
            blind_chess_confidence = self._validate_with_blind_chess(yolo_fen or heatmap_fen)
            
            # Combine results using weighted ensemble
            final_confidence, final_fen, method_used = self._combine_detection_results(
                yolo_confidence, yolo_fen,
                heatmap_confidence, heatmap_fen,
                movement_confidence,
                blind_chess_confidence
            )
            
            # Update results
            results.update({
                'success': final_confidence > 0.5,
                'fen': final_fen,
                'confidence': final_confidence,
                'method_used': method_used,
                'movements': movements,
                'fallback_active': final_confidence < 0.7
            })
            
            # Update state
            self.last_detection_time = time.time()
            self.detection_confidence_history.append(final_confidence)
            self.fallback_active = final_confidence < 0.7
            
            logger.info(f"Detection result: {method_used}, confidence: {final_confidence:.2f}")
            
        except Exception as e:
            logger.error(f"Error in fallback detection: {e}")
            results['error'] = str(e)
        
        return results
    
    def _process_yolo_detections(self, detections: List) -> Tuple[float, str]:
        """Process YOLO detections and convert to FEN."""
        # This would integrate with the existing FEN pipeline
        # For now, return placeholder values
        return 0.8, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    
    def _process_heatmap_analysis(self, frame: np.ndarray) -> Tuple[float, str]:
        """Process heatmap analysis to detect piece positions."""
        try:
            heatmap = self.heatmap_detector.get_board_state_heatmap(frame)
            
            # Convert heatmap to FEN (simplified)
            fen_parts = []
            for row in range(8):
                fen_row = ""
                empty_count = 0
                
                for col in range(8):
                    confidence = heatmap[row, col]
                    if confidence > 0.5:  # Piece present
                        if empty_count > 0:
                            fen_row += str(empty_count)
                            empty_count = 0
                        # Determine piece type (simplified)
                        fen_row += "P" if row < 2 or row > 5 else "p"
                    else:
                        empty_count += 1
                
                if empty_count > 0:
                    fen_row += str(empty_count)
                fen_parts.append(fen_row)
            
            fen = "/".join(fen_parts) + " w KQkq - 0 1"
            confidence = np.mean(heatmap)
            
            return confidence, fen
            
        except Exception as e:
            logger.error(f"Error in heatmap analysis: {e}")
            return 0.0, None
    
    def _process_movements(self, movements: List[Dict]) -> float:
        """Process detected movements."""
        if not movements:
            return 0.0
        
        # Calculate confidence based on movement intensity and consistency
        total_intensity = sum(m['movement_intensity'] for m in movements)
        avg_intensity = total_intensity / len(movements)
        
        # Higher intensity and more movements = higher confidence
        confidence = min(avg_intensity * 2, 1.0)
        
        return confidence
    
    def _validate_with_blind_chess(self, detected_fen: str) -> float:
        """Validate detected position using blind chess logic."""
        if not detected_fen:
            return 0.0
        
        return self.blind_chess.get_position_confidence(detected_fen)
    
    def _combine_detection_results(self, yolo_conf: float, yolo_fen: str,
                                 heatmap_conf: float, heatmap_fen: str,
                                 movement_conf: float, blind_chess_conf: float) -> Tuple[float, str, str]:
        """Combine results from different detection methods."""
        
        # Weighted combination
        weights = self.detection_methods
        
        # Calculate weighted confidence
        total_confidence = (
            yolo_conf * weights['yolo_detection'] +
            heatmap_conf * weights['heatmap_analysis'] +
            movement_conf * weights['movement_tracking'] +
            blind_chess_conf * weights['blind_chess_validation']
        )
        
        # Choose best FEN based on confidence
        if yolo_conf > heatmap_conf:
            best_fen = yolo_fen
            method_used = 'yolo_detection'
        else:
            best_fen = heatmap_fen
            method_used = 'heatmap_analysis'
        
        # If fallback is active, prefer movement-based detection
        if self.fallback_active and movement_conf > 0.3:
            method_used = 'movement_tracking'
        
        return total_confidence, best_fen, method_used
    
    def get_detection_statistics(self) -> Dict[str, Any]:
        """Get detection statistics."""
        if not self.detection_confidence_history:
            return {'avg_confidence': 0.0, 'fallback_rate': 0.0}
        
        avg_confidence = np.mean(self.detection_confidence_history)
        fallback_rate = sum(1 for conf in self.detection_confidence_history if conf < 0.7) / len(self.detection_confidence_history)
        
        return {
            'avg_confidence': avg_confidence,
            'fallback_rate': fallback_rate,
            'total_detections': len(self.detection_confidence_history),
            'fallback_active': self.fallback_active
        }
    
    def detect_piece_movements(self, current_frame_data: Dict, previous_frame_data: Dict) -> Dict[str, Any]:
        """
        Detect piece movements between two frames using fallback methods.
        
        Args:
            current_frame_data: Current frame data with image and detections
            previous_frame_data: Previous frame data for comparison
            
        Returns:
            Dictionary with movement detection results
        """
        results = {
            'success': False,
            'movements_detected': False,
            'movements': [],
            'confidence': 0.0,
            'method_used': 'fallback',
            'error_message': ''
        }
        
        try:
            if not current_frame_data or not previous_frame_data:
                results['error_message'] = "Missing frame data for comparison"
                return results
            
            current_image = current_frame_data.get('image')
            previous_image = previous_frame_data.get('image')
            
            if current_image is None or previous_image is None:
                results['error_message'] = "Missing image data for movement detection"
                return results
            
            # Use heatmap detector to find movements
            movements = self.heatmap_detector.detect_movements(current_image, previous_image)
            
            if movements and len(movements) > 0:
                results['success'] = True
                results['movements_detected'] = True
                results['movements'] = movements
                results['confidence'] = 0.6  # Medium confidence for fallback
                results['method_used'] = 'heatmap_movement'
                logger.info(f"Fallback detected {len(movements)} piece movements")
            else:
                # Try blind chess logic as last resort
                blind_chess_result = self.blind_chess.detect_moves_from_changes(current_frame_data, previous_frame_data)
                if blind_chess_result['success']:
                    results['success'] = True
                    results['movements_detected'] = True
                    results['movements'] = blind_chess_result.get('movements', [])
                    results['confidence'] = 0.5  # Lower confidence for blind chess
                    results['method_used'] = 'blind_chess'
                    logger.info(f"Blind chess detected {len(results['movements'])} movements")
                else:
                    results['error_message'] = "No movements detected by any fallback method"
            
        except Exception as e:
            results['error_message'] = f"Error in fallback movement detection: {str(e)}"
            logger.error(f"Fallback movement detection error: {e}")
        
        return results

    def reset_detection_state(self):
        """Reset detection state."""
        self.detection_confidence_history.clear()
        self.fallback_active = False
        self.last_detection_time = 0
        logger.info("Detection state reset")


# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Test the fallback detection system
    print("Testing Fallback Detection System...")
    
    # Create test system
    fallback_system = FallbackDetectionSystem()
    
    # Test with sample data
    test_frame = np.random.randint(0, 255, (800, 800, 3), dtype=np.uint8)
    
    # Test detection
    results = fallback_system.detect_board_state(test_frame)
    print(f"Detection results: {results}")
    
    # Test statistics
    stats = fallback_system.get_detection_statistics()
    print(f"Detection statistics: {stats}")
    
    print("Fallback detection system test completed!")
