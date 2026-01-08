"""
Chess Movement Controller

Provides the main interface for chess-specific robot movements, integrating
the waypoint system and movement orchestrator with chess game logic.
"""

import chess
import numpy as np
from typing import Optional, Tuple, Dict, Any
import logging
from .waypoint_system import WaypointSystem
from .movement_orchestrator import MovementOrchestrator

class ChessMovementController:
    """
    Main controller for chess robot movements.
    
    Provides chess move validation and execution, integration with chess game state,
    movement type detection, error handling and recovery, and board state tracking.
    """
    
    def __init__(self, use_viewer: bool = True, movement_orchestrator: Optional[MovementOrchestrator] = None):
        self.logger = logging.getLogger(__name__)
        self.use_viewer = use_viewer
        
        if movement_orchestrator is not None:
            self.movement_orchestrator = movement_orchestrator
            self.waypoint_system = movement_orchestrator.waypoint_system
        else:
            self.waypoint_system = WaypointSystem()
            self.movement_orchestrator = MovementOrchestrator(self.waypoint_system)
        
        self.board_state = [[None for _ in range(8)] for _ in range(8)]
        self.robot_is_white = True
        
        self.movement_count = 0
        self.successful_movements = 0
        self.failed_movements = 0
        
        self.logger.info("Chess Movement Controller initialized")
    
    def execute_move(self, move_uci: str, board: chess.Board) -> bool:
        """
        Execute a chess move on the robot.
        
        Args:
            move_uci: Move in UCI format (e.g., 'e2e4')
            board: Current chess board state
            
        Returns:
            True if successful, False otherwise
        """
        self.movement_count += 1
        self.logger.info(f"Executing move {self.movement_count}: {move_uci}")
        
        try:
            # Validate move
            if not self._validate_move(move_uci, board):
                self.logger.error(f"Invalid move: {move_uci}")
                self.failed_movements += 1
                return False
            
            # Parse move
            move = chess.Move.from_uci(move_uci)
            from_square = chess.square_name(move.from_square)
            to_square = chess.square_name(move.to_square)
            
            # Determine move type and execute appropriate sequence
            if self._is_castling(move, board):
                success = self._execute_castling(move, board)
            elif self._is_en_passant(move, board):
                success = self._execute_en_passant(move, board)
            elif self._is_capture(move, board):
                success = self._execute_capture(move, board)
            else:
                success = self._execute_normal_move(move, board)
            
            # Update statistics
            if success:
                self.successful_movements += 1
                self._update_board_state(move, board)
                self.logger.info(f"Move {move_uci} executed successfully")
            else:
                self.failed_movements += 1
                self.logger.error(f"Move {move_uci} failed")
            
            return success
            
        except Exception as e:
            self.logger.error(f"Error executing move {move_uci}: {e}")
            self.failed_movements += 1
            return False
    
    def _validate_move(self, move_uci: str, board: chess.Board) -> bool:
        """Validate that a move is legal."""
        try:
            move = chess.Move.from_uci(move_uci)
            return move in board.legal_moves
        except:
            return False
    
    def _is_castling(self, move: chess.Move, board: chess.Board) -> bool:
        """Check if move is castling."""
        return board.is_castling(move)
    
    def _is_en_passant(self, move: chess.Move, board: chess.Board) -> bool:
        """Check if move is en passant."""
        return board.is_en_passant(move)
    
    def _is_capture(self, move: chess.Move, board: chess.Board) -> bool:
        """Check if move is a capture."""
        return board.is_capture(move)
    
    def _execute_castling(self, move: chess.Move, board: chess.Board) -> bool:
        """Execute castling move."""
        is_white = board.turn == chess.WHITE
        is_long_castle = move.to_square < move.from_square  # Queenside
        
        self.logger.info(f"Executing castling: {'white' if is_white else 'black'} {'queenside' if is_long_castle else 'kingside'}")
        
        return self.movement_orchestrator.castling_sequence(is_white, is_long_castle)
    
    def _execute_en_passant(self, move: chess.Move, board: chess.Board) -> bool:
        """Execute en passant move."""
        from_square = chess.square_name(move.from_square)
        to_square = chess.square_name(move.to_square)
        
        self.logger.info(f"Executing en passant: {from_square} -> {to_square}")
        
        return self.movement_orchestrator.en_passant_sequence(from_square, to_square)
    
    def _execute_capture(self, move: chess.Move, board: chess.Board) -> bool:
        """Execute capture move."""
        from_square = chess.square_name(move.from_square)
        to_square = chess.square_name(move.to_square)
        
        # Determine captured piece color
        captured_piece = board.piece_at(move.to_square)
        captured_color = "white" if captured_piece and captured_piece.color == chess.WHITE else "black"
        
        self.logger.info(f"Executing capture: {from_square} -> {to_square} (capturing {captured_color})")
        
        return self.movement_orchestrator.capture_sequence(from_square, to_square, captured_color)
    
    def _execute_normal_move(self, move: chess.Move, board: chess.Board) -> bool:
        """Execute normal move."""
        from_square = chess.square_name(move.from_square)
        to_square = chess.square_name(move.to_square)
        
        self.logger.info(f"Executing normal move: {from_square} -> {to_square}")
        
        return self.movement_orchestrator.basic_pick_and_place(from_square, to_square)
    
    def _update_board_state(self, move: chess.Move, board: chess.Board):
        """Update internal board state tracking."""
        from_square = chess.square_name(move.from_square)
        to_square = chess.square_name(move.to_square)
        
        # Convert square names to array indices
        from_file = ord(from_square[0]) - ord('a')
        from_rank = int(from_square[1]) - 1
        to_file = ord(to_square[0]) - ord('a')
        to_rank = int(to_square[1]) - 1
        
        # Move piece
        piece = self.board_state[7-from_rank][from_file]
        self.board_state[7-from_rank][from_file] = None
        self.board_state[7-to_rank][to_file] = piece
        
        # Handle special moves
        if board.is_castling(move):
            self._update_castling_board_state(move, board)
        elif board.is_en_passant(move):
            self._update_en_passant_board_state(move, board)
    
    def _update_castling_board_state(self, move: chess.Move, board: chess.Board):
        """Update board state for castling."""
        # Update both king and rook positions
        pass
    
    def _update_en_passant_board_state(self, move: chess.Move, board: chess.Board):
        """Update board state for en passant."""
        # Remove the captured pawn
        pass
    
    def reset_robot(self) -> bool:
        """Reset robot to home position."""
        self.logger.info("Resetting robot to home position")
        return self.movement_orchestrator.go_to_safe_position()
    
    def observe_board(self) -> bool:
        """Move robot to observation position."""
        self.logger.info("Moving robot to observation position")
        return self.movement_orchestrator.go_to_observe_position()
    
    def get_movement_statistics(self) -> Dict[str, Any]:
        """Get movement statistics."""
        success_rate = (self.successful_movements / self.movement_count * 100) if self.movement_count > 0 else 0
        
        return {
            'total_movements': self.movement_count,
            'successful_movements': self.successful_movements,
            'failed_movements': self.failed_movements,
            'success_rate': success_rate
        }
    
    def print_board_state(self):
        """Print current board state."""
        print("\n=== Robot Board State ===")
        for rank in range(8):
            row = []
            for file in range(8):
                piece = self.board_state[rank][file]
                if piece:
                    row.append(piece)
                else:
                    row.append('.')
            print(f"{8-rank} {' '.join(row)}")
        print("  a b c d e f g h")
        print("=======================\n")
    
    def test_movement_sequence(self) -> bool:
        """Test basic movement sequence."""
        self.logger.info("Testing movement sequence...")
        
        try:
            # Test sequence: e2e4, d7d5, Ng1f3
            test_moves = [
                ("e2", "e4"),
                ("d7", "d5"),
                ("g1", "f3")
            ]
            
            for from_sq, to_sq in test_moves:
                self.logger.info(f"Testing move: {from_sq} -> {to_sq}")
                success = self.movement_orchestrator.basic_pick_and_place(from_sq, to_sq)
                if not success:
                    self.logger.error(f"Test move failed: {from_sq} -> {to_sq}")
                    return False
            
            self.logger.info("Movement sequence test completed successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Error in movement sequence test: {e}")
            return False
    
    def calibrate_board(self) -> bool:
        """Calibrate board positions."""
        self.logger.info("Starting board calibration...")
        
        try:
            # Move to each corner to verify calibration
            corners = ['a1', 'a8', 'h8', 'h1']
            
            for corner in corners:
                self.logger.info(f"Calibrating corner: {corner}")
                waypoints = self.waypoint_system.get_square_waypoints(corner)
                if waypoints['hover']:
                    success = self.movement_orchestrator._move_to_waypoint(waypoints['hover'], 2.0)
                    if not success:
                        self.logger.error(f"Failed to calibrate {corner}")
                        return False
            
            self.logger.info("Board calibration completed successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Error in board calibration: {e}")
            return False
