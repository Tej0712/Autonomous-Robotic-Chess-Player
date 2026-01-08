"""
Chess State Validator and FEN Generator
Uses chess rules and initial board state to validate and correct piece detections.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)

class ChessStateValidator:
    """
    Validates and corrects chess piece detections using chess rules and initial board state.
    """
    
    def __init__(self):
        # Standard starting position FEN
        self.initial_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        self.initial_board = self._fen_to_board(self.initial_fen)
        
        # Piece counts for validation
        self.max_piece_counts = {
            'K': 1, 'Q': 1, 'R': 2, 'B': 2, 'N': 2, 'P': 8,  # White pieces
            'k': 1, 'q': 1, 'r': 2, 'b': 2, 'n': 2, 'p': 8   # Black pieces
        }
        
        # Confidence thresholds
        self.high_confidence_threshold = 0.7
        self.medium_confidence_threshold = 0.4
        self.low_confidence_threshold = 0.2
    
    def _fen_to_board(self, fen: str) -> List[List[str]]:
        """Convert FEN string to 8x8 board representation."""
        board = [['' for _ in range(8)] for _ in range(8)]
        fen_parts = fen.split(' ')
        board_fen = fen_parts[0]
        
        row = 0
        col = 0
        
        for char in board_fen:
            if char == '/':
                row += 1
                col = 0
            elif char.isdigit():
                col += int(char)
            else:
                board[row][col] = char
                col += 1
                
        return board
    
    def _board_to_fen(self, board: List[List[str]]) -> str:
        """Convert 8x8 board to FEN string."""
        fen_rows = []
        
        for row in board:
            fen_row = ''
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
            
            fen_rows.append(fen_row)
        
        return '/'.join(fen_rows)
    
    def validate_and_correct_detections(self, 
                                      detections: List[Tuple[str, float, float, float]], 
                                      use_initial_state: bool = True) -> Dict:
        """
        Validate and correct piece detections using chess rules and initial state.
        
        Args:
            detections: List of (class_name, x_norm, y_norm, confidence) tuples
            use_initial_state: Whether to use initial board state as reference
            
        Returns:
            Dictionary with corrected FEN, validation info, and confidence scores
        """
        results = {
            'corrected_fen': '8/8/8/8/8/8/8/8',
            'original_fen': '8/8/8/8/8/8/8/8',
            'validation_passed': False,
            'confidence_score': 0.0,
            'corrections_made': [],
            'missing_pieces': [],
            'extra_pieces': []
        }
        
        try:
            # Convert detections to board
            detected_board = self._detections_to_board(detections)
            results['original_fen'] = self._board_to_fen(detected_board)
            
            # Count pieces by type
            piece_counts = self._count_pieces(detected_board)
            
            # Validate piece counts
            validation_results = self._validate_piece_counts(piece_counts)
            
            # Apply corrections based on confidence levels
            corrected_board = self._apply_corrections(
                detected_board, detections, validation_results, use_initial_state
            )
            
            # Generate final FEN
            results['corrected_fen'] = self._board_to_fen(corrected_board)
            results['validation_passed'] = self._final_validation(corrected_board)
            results['confidence_score'] = self._calculate_confidence_score(detections, corrected_board)
            
            logger.info(f"Validation completed. Confidence: {results['confidence_score']:.2f}")
            
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            results['corrected_fen'] = results['original_fen']
        
        return results
    
    def _detections_to_board(self, detections: List[Tuple[str, float, float, float]]) -> List[List[str]]:
        """Convert YOLO detections to 8x8 board representation."""
        board = [['' for _ in range(8)] for _ in range(8)]
        
        # Map YOLO class names to FEN notation
        piece_map = {
            'white-pawn': 'P', 'white-rook': 'R', 'white-knight': 'N',
            'white-bishop': 'B', 'white-queen': 'Q', 'white-king': 'K',
            'black-pawn': 'p', 'black-rook': 'r', 'black-knight': 'n',
            'black-bishop': 'b', 'black-queen': 'q', 'black-king': 'k'
        }
        
        for class_name, x_norm, y_norm, confidence in detections:
            if class_name in piece_map and confidence >= self.low_confidence_threshold:
                col = int(x_norm * 8)
                row = int(y_norm * 8)
                
                # Ensure coordinates are within bounds
                col = max(0, min(7, col))
                row = max(0, min(7, row))
                
                # Only place piece if square is empty or confidence is higher
                if board[row][col] == '' or confidence > self.medium_confidence_threshold:
                    board[row][col] = piece_map[class_name]
        
        return board
    
    def _count_pieces(self, board: List[List[str]]) -> Dict[str, int]:
        """Count pieces by type on the board."""
        counts = {piece: 0 for piece in self.max_piece_counts.keys()}
        
        for row in board:
            for cell in row:
                if cell in counts:
                    counts[cell] += 1
        
        return counts
    
    def _validate_piece_counts(self, piece_counts: Dict[str, int]) -> Dict:
        """Validate piece counts against chess rules."""
        validation = {
            'valid': True,
            'missing_pieces': [],
            'extra_pieces': [],
            'violations': []
        }
        
        for piece, count in piece_counts.items():
            max_allowed = self.max_piece_counts[piece]
            
            if count > max_allowed:
                validation['valid'] = False
                validation['extra_pieces'].append((piece, count - max_allowed))
                validation['violations'].append(f"Too many {piece}: {count} > {max_allowed}")
            elif count < max_allowed and piece in ['K', 'k']:  # Kings are required
                validation['valid'] = False
                validation['missing_pieces'].append((piece, max_allowed - count))
                validation['violations'].append(f"Missing {piece}: {count} < {max_allowed}")
        
        return validation
    
    def _apply_corrections(self, 
                          board: List[List[str]], 
                          detections: List[Tuple[str, float, float, float]],
                          validation_results: Dict,
                          use_initial_state: bool) -> List[List[str]]:
        """Apply corrections to the board based on validation results."""
        corrected_board = [row[:] for row in board]  # Deep copy
        
        # Handle missing kings (critical)
        if validation_results['missing_pieces']:
            for piece, count in validation_results['missing_pieces']:
                if piece in ['K', 'k']:
                    # Try to find the king in low-confidence detections
                    king_found = self._find_missing_king(detections, piece)
                    if king_found:
                        row, col = king_found
                        corrected_board[row][col] = piece
                        logger.info(f"Corrected missing {piece} at ({row}, {col})")
        
        # Handle extra pieces (remove duplicates)
        if validation_results['extra_pieces']:
            for piece, excess_count in validation_results['extra_pieces']:
                self._remove_extra_pieces(corrected_board, piece, excess_count, detections)
        
        # Use initial state to fill gaps if requested
        if use_initial_state:
            corrected_board = self._fill_gaps_with_initial_state(corrected_board)
        
        return corrected_board
    
    def _find_missing_king(self, detections: List[Tuple[str, float, float, float]], king_type: str) -> Optional[Tuple[int, int]]:
        """Find missing king in low-confidence detections."""
        king_class = 'white-king' if king_type == 'K' else 'black-king'
        
        for class_name, x_norm, y_norm, confidence in detections:
            if class_name == king_class and confidence >= self.low_confidence_threshold:
                col = int(x_norm * 8)
                row = int(y_norm * 8)
                col = max(0, min(7, col))
                row = max(0, min(7, row))
                return (row, col)
        
        return None
    
    def _remove_extra_pieces(self, board: List[List[str]], piece: str, excess_count: int, detections: List[Tuple[str, float, float, float]]):
        """Remove extra pieces based on confidence scores."""
        piece_positions = []
        
        # Find all positions of this piece type
        for row in range(8):
            for col in range(8):
                if board[row][col] == piece:
                    # Find confidence for this position
                    confidence = self._get_confidence_at_position(detections, row, col)
                    piece_positions.append((row, col, confidence))
        
        # Sort by confidence (lowest first) and remove excess
        piece_positions.sort(key=lambda x: x[2])
        
        for i in range(excess_count):
            if i < len(piece_positions):
                row, col, _ = piece_positions[i]
                board[row][col] = ''
                logger.info(f"Removed extra {piece} at ({row}, {col})")
    
    def _get_confidence_at_position(self, detections: List[Tuple[str, float, float, float]], row: int, col: int) -> float:
        """Get confidence score for a specific board position."""
        target_x = (col + 0.5) / 8.0
        target_y = (row + 0.5) / 8.0
        
        best_confidence = 0.0
        
        for _, x_norm, y_norm, confidence in detections:
            if abs(x_norm - target_x) < 0.1 and abs(y_norm - target_y) < 0.1:
                best_confidence = max(best_confidence, confidence)
        
        return best_confidence
    
    def _fill_gaps_with_initial_state(self, board: List[List[str]]) -> List[List[str]]:
        """Fill empty squares with pieces from initial state if reasonable."""
        filled_board = [row[:] for row in board]
        
        for row in range(8):
            for col in range(8):
                if filled_board[row][col] == '':
                    initial_piece = self.initial_board[row][col]
                    
                    # Only fill if it's a reasonable piece for this position
                    if self._is_reasonable_piece_placement(initial_piece, row, col, filled_board):
                        filled_board[row][col] = initial_piece
                        logger.info(f"Filled gap at ({row}, {col}) with {initial_piece}")
        
        return filled_board
    
    def _is_reasonable_piece_placement(self, piece: str, row: int, col: int, board: List[List[str]]) -> bool:
        """Check if placing a piece at a position is reasonable."""
        if piece == '':
            return False
        
        # Check if we already have too many of this piece type
        piece_counts = self._count_pieces(board)
        if piece_counts[piece] >= self.max_piece_counts[piece]:
            return False
        
        # Check for basic chess rules
        if piece in ['P', 'p']:  # Pawns
            # Pawns shouldn't be on first or last rank
            if row == 0 or row == 7:
                return False
        
        return True
    
    def _final_validation(self, board: List[List[str]]) -> bool:
        """Perform final validation of the corrected board."""
        piece_counts = self._count_pieces(board)
        
        # Check for required pieces
        if piece_counts['K'] != 1 or piece_counts['k'] != 1:
            return False
        
        # Check for reasonable piece counts
        for piece, count in piece_counts.items():
            if count > self.max_piece_counts[piece]:
                return False
        
        return True
    
    def _calculate_confidence_score(self, detections: List[Tuple[str, float, float, float]], board: List[List[str]]) -> float:
        """Calculate overall confidence score for the board state."""
        if not detections:
            return 0.0
        
        total_confidence = sum(conf for _, _, _, conf in detections)
        avg_confidence = total_confidence / len(detections)
        
        # Bonus for having both kings
        piece_counts = self._count_pieces(board)
        king_bonus = 0.1 if piece_counts['K'] == 1 and piece_counts['k'] == 1 else 0.0
        
        # Penalty for too many pieces
        piece_penalty = 0.0
        for piece, count in piece_counts.items():
            if count > self.max_piece_counts[piece]:
                piece_penalty += 0.05 * (count - self.max_piece_counts[piece])
        
        final_score = min(1.0, avg_confidence + king_bonus - piece_penalty)
        return max(0.0, final_score)


def test_chess_state_validator():
    """Test the chess state validator."""
    validator = ChessStateValidator()
    
    # Test with some sample detections
    test_detections = [
        ('white-king', 0.5, 0.5, 0.8),  # e1
        ('black-king', 0.5, 0.3, 0.7),  # e8
        ('white-pawn', 0.1, 0.4, 0.6),  # a2
        ('white-pawn', 0.2, 0.4, 0.5),  # b2
    ]
    
    results = validator.validate_and_correct_detections(test_detections)
    
    print(f"Original FEN: {results['original_fen']}")
    print(f"Corrected FEN: {results['corrected_fen']}")
    print(f"Validation Passed: {results['validation_passed']}")
    print(f"Confidence Score: {results['confidence_score']:.2f}")


if __name__ == "__main__":
    test_chess_state_validator()
