"""
Move Detection and Validation System

This module provides advanced move detection capabilities that can:
- Detect moves from FEN changes
- Validate moves for legality
- Handle move conflicts and errors
- Provide move confidence scoring
- Support move correction mechanisms
"""

import chess
import logging
from typing import Optional, Dict, List, Tuple, Any
from datetime import datetime
import numpy as np

logger = logging.getLogger(__name__)

class MoveDetector:
    """
    Advanced move detection system for chess games.
    
    Features:
    - FEN-based move detection
    - Move validation and legality checking
    - Confidence scoring for detected moves
    - Move conflict resolution
    - Error handling and recovery
    """
    
    def __init__(self, confidence_threshold: float = 0.8):
        """
        Initialize the move detector.
        
        Args:
            confidence_threshold: Minimum confidence for move acceptance
        """
        self.confidence_threshold = confidence_threshold
        self.move_history = []
        self.last_fen = None
        self.fen_stability_count = 0
        self.fen_stability_threshold = 3
        
        # Move detection statistics
        self.stats = {
            'moves_detected': 0,
            'moves_validated': 0,
            'moves_rejected': 0,
            'false_positives': 0,
            'detection_errors': 0
        }
        
        logger.info(f"MoveDetector initialized (confidence threshold: {confidence_threshold})")
    
    def detect_move(self, current_fen: str, previous_fen: str) -> Optional[Dict[str, Any]]:
        """
        Detect a move from FEN changes.
        
        Args:
            current_fen: Current board FEN
            previous_fen: Previous board FEN
            
        Returns:
            Dict containing move information or None if no move detected
        """
        try:
            if not current_fen or not previous_fen:
                return None
            
            # Check FEN stability
            if current_fen == self.last_fen:
                self.fen_stability_count += 1
            else:
                self.fen_stability_count = 1
                self.last_fen = current_fen
            
            # Only process if FEN is stable
            if self.fen_stability_count < self.fen_stability_threshold:
                return None
            
            # Create board objects
            current_board = chess.Board(current_fen)
            previous_board = chess.Board(previous_fen)
            
            # Find the move that leads from previous to current position
            move = self._find_move_between_positions(previous_board, current_board)
            
            if move:
                # Calculate move confidence
                confidence = self._calculate_move_confidence(move, previous_board, current_board)
                
                move_info = {
                    'move': move,
                    'move_uci': move.uci(),
                    'confidence': confidence,
                    'from_square': chess.square_name(move.from_square),
                    'to_square': chess.square_name(move.to_square),
                    'piece': previous_board.piece_at(move.from_square),
                    'captured_piece': previous_board.piece_at(move.to_square),
                    'is_capture': previous_board.piece_at(move.to_square) is not None,
                    'is_castling': move in previous_board.generate_castling_moves(),
                    'is_en_passant': move in previous_board.generate_en_passant_moves(),
                    'is_promotion': move.promotion is not None,
                    'timestamp': datetime.now().isoformat(),
                    'fen_before': previous_fen,
                    'fen_after': current_fen
                }
                
                self.stats['moves_detected'] += 1
                logger.info(f"Move detected: {move.uci()} (confidence: {confidence:.2f})")
                
                return move_info
            
            return None
            
        except Exception as e:
            logger.error(f"Error detecting move: {e}")
            self.stats['detection_errors'] += 1
            return None
    
    def _find_move_between_positions(self, from_board: chess.Board, to_board: chess.Board) -> Optional[chess.Move]:
        """
        Find the move that transforms from_board into to_board.
        
        Args:
            from_board: Source board position
            to_board: Target board position
            
        Returns:
            Chess move or None if no valid move found
        """
        try:
            # Check if positions are identical
            if from_board.board_fen() == to_board.board_fen():
                return None
            
            # Find legal move that leads to target position
            for move in from_board.legal_moves:
                test_board = from_board.copy()
                test_board.push(move)
                
                if test_board.board_fen() == to_board.board_fen():
                    return move
            
            return None
            
        except Exception as e:
            logger.error(f"Error finding move between positions: {e}")
            return None
    
    def _calculate_move_confidence(self, move: chess.Move, from_board: chess.Board, to_board: chess.Board) -> float:
        """
        Calculate confidence score for a detected move.
        
        Args:
            move: Detected move
            from_board: Source board
            to_board: Target board
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        try:
            confidence = 1.0
            
            # Base confidence from FEN stability
            stability_factor = min(self.fen_stability_count / self.fen_stability_threshold, 1.0)
            confidence *= stability_factor
            
            # Adjust confidence based on move characteristics
            if move in from_board.generate_castling_moves():
                # Castling moves are distinctive and high confidence
                confidence *= 1.1
            elif move in from_board.generate_en_passant_moves():
                # En passant is distinctive
                confidence *= 1.05
            elif move.promotion is not None:
                # Promotions are distinctive
                confidence *= 1.05
            elif from_board.piece_at(move.to_square) is not None:
                # Captures are more distinctive than non-captures
                confidence *= 1.02
            
            # Penalize if multiple pieces could move to the same square
            same_destination_moves = [
                m for m in from_board.legal_moves 
                if m.to_square == move.to_square and m != move
            ]
            if len(same_destination_moves) > 0:
                confidence *= 0.9
            
            # Ensure confidence is within bounds
            return max(0.0, min(1.0, confidence))
            
        except Exception as e:
            logger.error(f"Error calculating move confidence: {e}")
            return 0.5  # Default confidence
    
    def validate_move(self, move_info: Dict[str, Any], board: chess.Board) -> Tuple[bool, str]:
        """
        Validate a detected move.
        
        Args:
            move_info: Move information from detection
            board: Current chess board
            
        Returns:
            Tuple of (is_valid, reason)
        """
        try:
            move = move_info['move']
            
            # Check if move is legal
            if move not in board.legal_moves:
                self.stats['moves_rejected'] += 1
                return False, f"Move {move.uci()} is not legal"
            
            # Check confidence threshold
            if move_info['confidence'] < self.confidence_threshold:
                self.stats['moves_rejected'] += 1
                return False, f"Move confidence {move_info['confidence']:.2f} below threshold {self.confidence_threshold}"
            
            # Additional validation checks
            validation_result = self._additional_validation(move_info, board)
            if not validation_result[0]:
                self.stats['moves_rejected'] += 1
                return validation_result
            
            self.stats['moves_validated'] += 1
            return True, "Move is valid"
            
        except Exception as e:
            logger.error(f"Error validating move: {e}")
            self.stats['moves_rejected'] += 1
            return False, f"Validation error: {e}"
    
    def _additional_validation(self, move_info: Dict[str, Any], board: chess.Board) -> Tuple[bool, str]:
        """
        Perform additional validation checks.
        
        Args:
            move_info: Move information
            board: Current board
            
        Returns:
            Tuple of (is_valid, reason)
        """
        try:
            move = move_info['move']
            
            # Check for obvious blunders (basic heuristic)
            if self._is_obvious_blunder(move, board):
                return False, f"Move {move.uci()} appears to be a blunder"
            
            # Check for move consistency with piece type
            piece = board.piece_at(move.from_square)
            if piece and not self._is_move_consistent_with_piece(move, piece):
                return False, f"Move {move.uci()} inconsistent with piece type"
            
            return True, "Additional validation passed"
            
        except Exception as e:
            logger.error(f"Error in additional validation: {e}")
            return False, f"Additional validation error: {e}"
    
    def _is_obvious_blunder(self, move: chess.Move, board: chess.Board) -> bool:
        """
        Check if a move is an obvious blunder.
        
        Args:
            move: Move to check
            board: Current board
            
        Returns:
            True if move appears to be a blunder
        """
        try:
            # Check if move puts king in check
            test_board = board.copy()
            test_board.push(move)
            
            if test_board.is_check():
                # Check if it's a legal check (not self-check)
                if board.turn == chess.WHITE and test_board.is_check():
                    # White's turn, check if white king is in check
                    return test_board.king(chess.WHITE) is not None
                elif board.turn == chess.BLACK and test_board.is_check():
                    # Black's turn, check if black king is in check
                    return test_board.king(chess.BLACK) is not None
            
            return False
            
        except Exception as e:
            logger.error(f"Error checking for blunder: {e}")
            return False
    
    def _is_move_consistent_with_piece(self, move: chess.Move, piece: chess.Piece) -> bool:
        """
        Check if move is consistent with piece type.
        
        Args:
            move: Move to check
            piece: Piece making the move
            
        Returns:
            True if move is consistent
        """
        try:
            # Basic consistency checks
            if piece.piece_type == chess.PAWN:
                # Pawns can't move backwards
                if piece.color == chess.WHITE and move.to_square < move.from_square:
                    return False
                elif piece.color == chess.BLACK and move.to_square > move.from_square:
                    return False
            
            # Add more piece-specific checks as needed
            
            return True
            
        except Exception as e:
            logger.error(f"Error checking move consistency: {e}")
            return True  # Default to allowing the move
    
    def get_move_statistics(self) -> Dict[str, Any]:
        """
        Get move detection statistics.
        
        Returns:
            Dictionary containing statistics
        """
        total_detected = self.stats['moves_detected']
        validation_rate = (self.stats['moves_validated'] / total_detected * 100) if total_detected > 0 else 0
        rejection_rate = (self.stats['moves_rejected'] / total_detected * 100) if total_detected > 0 else 0
        
        return {
            'total_moves_detected': total_detected,
            'moves_validated': self.stats['moves_validated'],
            'moves_rejected': self.stats['moves_rejected'],
            'false_positives': self.stats['false_positives'],
            'detection_errors': self.stats['detection_errors'],
            'validation_rate': validation_rate,
            'rejection_rate': rejection_rate,
            'confidence_threshold': self.confidence_threshold,
            'fen_stability_threshold': self.fen_stability_threshold
        }
    
    def reset_statistics(self):
        """Reset move detection statistics."""
        self.stats = {
            'moves_detected': 0,
            'moves_validated': 0,
            'moves_rejected': 0,
            'false_positives': 0,
            'detection_errors': 0
        }
        logger.info("Move detection statistics reset")


class MoveCorrector:
    """
    Move correction system for handling invalid or conflicting moves.
    
    Features:
    - Automatic move correction
    - Conflict resolution
    - Board state recovery
    - Error handling
    """
    
    def __init__(self):
        """Initialize the move corrector."""
        self.correction_history = []
        self.stats = {
            'corrections_applied': 0,
            'conflicts_resolved': 0,
            'recovery_attempts': 0,
            'successful_recoveries': 0
        }
        
        logger.info("MoveCorrector initialized")
    
    def correct_move(self, invalid_move_info: Dict[str, Any], board: chess.Board) -> Optional[Dict[str, Any]]:
        """
        Attempt to correct an invalid move.
        
        Args:
            invalid_move_info: Information about the invalid move
            board: Current chess board
            
        Returns:
            Corrected move information or None if correction failed
        """
        try:
            self.stats['corrections_applied'] += 1
            
            # Try different correction strategies
            correction_strategies = [
                self._try_similar_move_correction,
                self._try_piece_replacement_correction,
                self._try_position_adjustment_correction
            ]
            
            for strategy in correction_strategies:
                corrected_move = strategy(invalid_move_info, board)
                if corrected_move:
                    self.correction_history.append({
                        'original_move': invalid_move_info,
                        'corrected_move': corrected_move,
                        'strategy': strategy.__name__,
                        'timestamp': datetime.now().isoformat()
                    })
                    
                    logger.info(f"Move corrected: {invalid_move_info['move_uci']} -> {corrected_move['move_uci']}")
                    return corrected_move
            
            logger.warning(f"Could not correct move: {invalid_move_info['move_uci']}")
            return None
            
        except Exception as e:
            logger.error(f"Error correcting move: {e}")
            return None
    
    def _try_similar_move_correction(self, invalid_move_info: Dict[str, Any], board: chess.Board) -> Optional[Dict[str, Any]]:
        """Try to find a similar legal move."""
        try:
            original_move = invalid_move_info['move']
            
            # Look for moves from the same square
            from_square_moves = [move for move in board.legal_moves if move.from_square == original_move.from_square]
            
            if from_square_moves:
                # Choose the move with the same destination if possible
                for move in from_square_moves:
                    if move.to_square == original_move.to_square:
                        return self._create_corrected_move_info(move, invalid_move_info, "same_destination")
                
                # Otherwise, choose the first available move
                corrected_move = from_square_moves[0]
                return self._create_corrected_move_info(corrected_move, invalid_move_info, "same_source")
            
            return None
            
        except Exception as e:
            logger.error(f"Error in similar move correction: {e}")
            return None
    
    def _try_piece_replacement_correction(self, invalid_move_info: Dict[str, Any], board: chess.Board) -> Optional[Dict[str, Any]]:
        """Try to find a move with a different piece to the same destination."""
        try:
            original_move = invalid_move_info['move']
            
            # Look for moves to the same destination
            to_square_moves = [move for move in board.legal_moves if move.to_square == original_move.to_square]
            
            if to_square_moves:
                # Choose the move with the highest piece value
                best_move = max(to_square_moves, key=lambda m: self._get_piece_value(board.piece_at(m.from_square)))
                return self._create_corrected_move_info(best_move, invalid_move_info, "same_destination")
            
            return None
            
        except Exception as e:
            logger.error(f"Error in piece replacement correction: {e}")
            return None
    
    def _try_position_adjustment_correction(self, invalid_move_info: Dict[str, Any], board: chess.Board) -> Optional[Dict[str, Any]]:
        """Try to find a move with adjusted position."""
        try:
            original_move = invalid_move_info['move']
            
            # Look for moves from nearby squares
            from_rank = chess.square_rank(original_move.from_square)
            from_file = chess.square_file(original_move.from_square)
            
            nearby_moves = []
            for rank_offset in [-1, 0, 1]:
                for file_offset in [-1, 0, 1]:
                    if rank_offset == 0 and file_offset == 0:
                        continue
                    
                    new_rank = from_rank + rank_offset
                    new_file = from_file + file_offset
                    
                    if 0 <= new_rank < 8 and 0 <= new_file < 8:
                        new_square = chess.square(new_file, new_rank)
                        moves_from_square = [move for move in board.legal_moves if move.from_square == new_square]
                        nearby_moves.extend(moves_from_square)
            
            if nearby_moves:
                # Choose the move closest to the original destination
                best_move = min(nearby_moves, key=lambda m: self._square_distance(m.to_square, original_move.to_square))
                return self._create_corrected_move_info(best_move, invalid_move_info, "nearby_position")
            
            return None
            
        except Exception as e:
            logger.error(f"Error in position adjustment correction: {e}")
            return None
    
    def _create_corrected_move_info(self, move: chess.Move, original_info: Dict[str, Any], strategy: str) -> Dict[str, Any]:
        """Create corrected move information."""
        return {
            'move': move,
            'move_uci': move.uci(),
            'confidence': original_info['confidence'] * 0.8,  # Reduce confidence for corrected moves
            'from_square': chess.square_name(move.from_square),
            'to_square': chess.square_name(move.to_square),
            'piece': original_info.get('piece'),
            'captured_piece': original_info.get('captured_piece'),
            'is_capture': original_info.get('is_capture', False),
            'is_castling': move in chess.Board().generate_castling_moves(),
            'is_en_passant': move in chess.Board().generate_en_passant_moves(),
            'is_promotion': move.promotion is not None,
            'timestamp': datetime.now().isoformat(),
            'correction_strategy': strategy,
            'original_move': original_info['move_uci']
        }
    
    def _get_piece_value(self, piece: Optional[chess.Piece]) -> int:
        """Get piece value for move selection."""
        if not piece:
            return 0
        
        piece_values = {
            chess.PAWN: 1,
            chess.KNIGHT: 3,
            chess.BISHOP: 3,
            chess.ROOK: 5,
            chess.QUEEN: 9,
            chess.KING: 100
        }
        
        return piece_values.get(piece.piece_type, 0)
    
    def _square_distance(self, square1: int, square2: int) -> float:
        """Calculate distance between two squares."""
        rank1, file1 = chess.square_rank(square1), chess.square_file(square1)
        rank2, file2 = chess.square_rank(square2), chess.square_file(square2)
        
        return ((rank1 - rank2) ** 2 + (file1 - file2) ** 2) ** 0.5
    
    def get_correction_statistics(self) -> Dict[str, Any]:
        """Get move correction statistics."""
        return {
            'corrections_applied': self.stats['corrections_applied'],
            'conflicts_resolved': self.stats['conflicts_resolved'],
            'recovery_attempts': self.stats['recovery_attempts'],
            'successful_recoveries': self.stats['successful_recoveries'],
            'success_rate': (self.stats['successful_recoveries'] / self.stats['recovery_attempts'] * 100) if self.stats['recovery_attempts'] > 0 else 0
        }


# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Test move detection
    print("Testing Move Detection System...")
    
    detector = MoveDetector(confidence_threshold=0.7)
    corrector = MoveCorrector()
    
    # Test with sample positions
    board = chess.Board()
    initial_fen = board.fen()
    
    # Make a move
    move = chess.Move.from_uci("e2e4")
    board.push(move)
    new_fen = board.fen()
    
    # Detect the move
    move_info = detector.detect_move(new_fen, initial_fen)
    
    if move_info:
        print(f"Move detected: {move_info['move_uci']}")
        print(f"Confidence: {move_info['confidence']:.2f}")
        
        # Validate the move
        is_valid, reason = detector.validate_move(move_info, chess.Board(initial_fen))
        print(f"Validation: {'Valid' if is_valid else 'Invalid'} - {reason}")
    
    # Test statistics
    stats = detector.get_move_statistics()
    print(f"\nDetection Statistics: {stats}")
    
    correction_stats = corrector.get_correction_statistics()
    print(f"Correction Statistics: {correction_stats}")
    
    print("Move detection system test completed!")
