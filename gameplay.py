#!/usr/bin/env python3
"""
Chess Gameplay Interface
Handles chess game logic, move detection, and Stockfish integration.
Works alongside run.py for vision detection.

Based on the architecture from SD02 project with improvements.
"""
from __future__ import annotations

import os
import sys
import json
import time
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import chess
import chess.pgn

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from chess_engine.stockfish_wrapper import StockfishWrapper
from integration.enhanced_gameplay_integration import EnhancedGameplayIntegration

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ChessEngine:
    """
    Wrapper for Stockfish chess engine.
    Based on SD02's Engine class with improvements.
    """
    
    def __init__(self, skill_level: int = 10, search_depth: int = 15):
        """
        Initialize the chess engine.
        
        Args:
            skill_level: Stockfish skill level (0-20)
            search_depth: Search depth in plies
        """
        self.stockfish = StockfishWrapper(skill_level=skill_level)
        self.current_depth = search_depth
        self.skill_level = skill_level
        
        # Start the engine
        if not self.stockfish.start_engine():
            raise RuntimeError("Failed to start Stockfish engine")
        
        logger.info(f"Chess engine initialized: skill={skill_level}, depth={search_depth}")
    
    def set_position(self, fen: str) -> None:
        try:
            if hasattr(self.stockfish, "set_position"):
                self.stockfish.set_position(fen)  # type: ignore[attr-defined]
            else:
                logger.debug("StockfishWrapper has no set_position(); relying on get_best_move().")
        except Exception as exc:
            logger.debug("Optional set_position failed: %s", exc)
        """
        Set the current position using a FEN string.
        
        Args:
            fen: FEN string representing the board state
        """
        # StockfishWrapper handles this internally when getting moves
        pass
    
    def get_best_move(self, board: chess.Board) -> Optional[chess.Move]:
        """
        Get the best move from the engine.
        
        Args:
            board: Current chess board state
            
        Returns:
            Best move, or None if no move available
        """
        try:
            # Convert board to FEN and get best move
            fen = board.fen()
            move_uci = self.stockfish.get_best_move(fen, time_limit=1.0)
            
            if move_uci:
                return chess.Move.from_uci(move_uci)
            return None
            
        except Exception as e:
            logger.error(f"Error getting best move: {e}")
            return None
    
    def get_evaluation(self, board: chess.Board) -> Optional[float]:
        """
        Get the current position evaluation.
        
        Args:
            board: Current chess board state
            
        Returns:
            Evaluation score in pawns (positive for White)
        """
        try:
            # StockfishWrapper doesn't have get_evaluation, return None for now
            # This can be added later if needed
            return None
        except Exception as e:
            logger.error(f"Error getting evaluation: {e}")
            return None
    
    def stop_engine(self):
        """Stop the Stockfish engine."""
        if self.stockfish:
            self.stockfish.stop_engine()


class GameState:
    """
    Handles gameplay logic including board state and integration with the engine.
    Based on SD02's GameState class with improvements.
    """
    
    def __init__(self, engine: ChessEngine, engine_plays_white: bool):
        """
        Initialize game state.
        
        Args:
            engine: ChessEngine instance
            engine_plays_white: True if engine plays as White
        """
        self.engine = engine
        self.board = chess.Board()
        self.engine_plays_white = engine_plays_white
        
        # PGN tracking
        self.pgn_game = chess.pgn.Game()
        self.pgn_node = self.pgn_game
        
        logger.info(f"Game state initialized. Engine plays: {'White' if engine_plays_white else 'Black'}")
    
    def set_fen(self, fen: str) -> None:
        """
        Set the current position using a FEN string.
        
        Args:
            fen: FEN string representing the board state
        """
        self.board.set_fen(fen)
        self.engine.set_position(fen)
        self.pgn_game.setup(fen)
        self.pgn_node = self.pgn_game
        logger.info(f"Position set to FEN: {fen}")
    
    def get_fen(self) -> str:
        """
        Get the current board state in FEN format.
        
        Returns:
            FEN string of current board position
        """
        return self.board.fen()
    
    def get_engine_move(self) -> Optional[str]:
        """
        Get the engine's best move (but don't play it).
        
        Returns:
            Move in UCI format, or None if no move available
        """
        move = self.engine.get_best_move(self.board)
        if move:
            return move.uci()
        return None
    
    def is_engine_turn(self) -> bool:
        """
        Check if it's the engine's turn to move.
        
        Returns:
            True if engine should move
        """
        return self.board.turn == (chess.WHITE if self.engine_plays_white else chess.BLACK)
    
    def offer_move(self, move_uci: str, by_white: Optional[bool] = None) -> bool:
        """
        Attempt to make a move. Returns False if the move is illegal or out of turn.
        
        Args:
            move_uci: UCI move string (e.g., 'e2e4')
            by_white: If specified, checks that the move is made by the correct side
            
        Returns:
            True if move is legal and accepted, False otherwise
        """
        try:
            move = chess.Move.from_uci(move_uci)
            
            if move not in self.board.legal_moves:
                logger.warning(f"Move {move_uci} is not legal")
                return False
            
            if by_white is not None and by_white != (self.board.turn == chess.WHITE):
                logger.warning(f"Move {move_uci} is out of turn")
                return False
            
            self.board.push(move)
            self.engine.set_position(self.board.fen())
            self.pgn_node = self.pgn_node.add_variation(move)
            return True
            
        except Exception as e:
            logger.error(f"Error offering move {move_uci}: {e}")
            return False
    
    def get_algebraic(self, uci: str) -> str:
        """
        Convert UCI move to algebraic notation.
        
        Args:
            uci: UCI move string
            
        Returns:
            Algebraic notation (e.g., "Nf3")
        """
        try:
            move = chess.Move.from_uci(uci)
            return self.board.san(move)
        except (AssertionError, ValueError) as e:
            logger.error(f"Error converting {uci} to algebraic: {e}")
            return "<Illegal>"
    
    def print_board(self) -> None:
        """Print the current board in Unicode format."""
        print()
        print(f"FEN: {self.get_fen()}")
        
        # Show whose turn it is
        if self.board.turn == chess.WHITE:
            print("Turn: WHITE to move")
        else:
            print("Turn: BLACK to move")
        
        print(self.prettify_board(self.board))
    
    def get_pgn(self) -> str:
        """Get the game in PGN format."""
        return str(self.pgn_game)
    
    @staticmethod
    def prettify_board(board: chess.Board) -> str:
        """
        Convert board to pretty Unicode string.
        
        Args:
            board: Chess board
            
        Returns:
            Pretty formatted board string
        """
        unicode_pieces = {
            'P': '♙', 'N': '♘', 'B': '♗', 'R': '♖', 'Q': '♕', 'K': '♔',
            'p': '♟', 'n': '♞', 'b': '♝', 'r': '♜', 'q': '♛', 'k': '♚',
        }
        
        board_array = [[' ' for _ in range(8)] for _ in range(8)]
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                row = 7 - (square // 8)
                col = square % 8
                board_array[row][col] = unicode_pieces[piece.symbol()]
        
        top = "      ┌───" + "┬───" * 7 + "┐"
        mid = "      ├───" + "┼───" * 7 + "┤"
        bot = "      └───" + "┴───" * 7 + "┘"
        rows = ["", top]
        
        for i, row in enumerate(board_array):
            rank = 8 - i
            line = [f"    {rank} │"]
            for cell in row:
                line.append(f" {cell} │")
            rows.append("".join(line))
            if i != 7:
                rows.append(mid)
        
        rows.append(bot)
        rows.append("        a   b   c   d   e   f   g   h")
        rows.append("")
        return "\n".join(rows)
    
    @staticmethod
    def classify_move(move_uci: str, board: chess.Board) -> Tuple[bool, bool]:
        """
        Classify if a move is a capture or en passant.
        
        Args:
            move_uci: UCI move string
            board: Board before the move
            
        Returns:
            Tuple of (is_capture, is_en_passant)
        """
        move = chess.Move.from_uci(move_uci)
        return board.is_capture(move), board.is_en_passant(move)
    
    @staticmethod
    def get_move_diff(current_board: chess.Board, detected_fen: str) -> Optional[str]:
        """
        Find the move that transitions current_board to the detected position.
        
        Args:
            current_board: Current board state
            detected_fen: Detected FEN from vision system
            
        Returns:
            UCI move string if found, None otherwise
        """
        try:
            detected_board = chess.Board(detected_fen)
            
            # Compare board_fen (position only, not turn/castling/etc)
            detected_position = detected_board.board_fen()
            
            for move in current_board.legal_moves:
                test_board = current_board.copy()
                test_board.push(move)
                
                if test_board.board_fen() == detected_position:
                    return move.uci()
            
            return None
            
        except Exception as e:
            logger.error(f"Error finding move diff: {e}")
            return None


class GameManager:
    """
    Main game manager that handles the game loop and coordinates between
    vision detection and game logic.
    Based on SD02's GameManager with improvements.
    """
    
    def __init__(
        self,
        stockfish_skill: int = 10,
        search_depth: int = 15,
        engine_plays_white: bool = False,
    ):
        """
        Initialize the game manager.
        
        Args:
            stockfish_skill: Stockfish skill level (0-20)
            search_depth: Search depth in plies
            engine_plays_white: True if engine plays as White
        """
        self.engine = ChessEngine(skill_level=stockfish_skill, search_depth=search_depth)
        self.game = GameState(self.engine, engine_plays_white)
        self.engine_plays_white = engine_plays_white
        
        # Enhanced gameplay integration
        self.enhanced_integration = EnhancedGameplayIntegration(
            stockfish_skill=stockfish_skill
        )
        
        # Communication files
        self.data_dir = Path("gameplay_data")
        self.data_dir.mkdir(exist_ok=True)
        self.frame_data_file = self.data_dir / "latest_frame_data.json"
        self.game_state_file = self.data_dir / "game_state.json"
        
        # Tracking
        self.last_frame_timestamp = 0
        self.move_history = []
        
        print("="*80)
        print("    CHESS GAMEPLAY MANAGER")
        print("="*80)
        if engine_plays_white:
            print("YOU play as: BLACK")
            print("STOCKFISH plays as: WHITE")
        else:
            print("YOU play as: WHITE") 
            print("STOCKFISH plays as: BLACK")
        print(f"Stockfish skill level: {stockfish_skill}")
        print(f"Search depth: {search_depth}")
        print("="*80)
        print()
    
    def start_new_game(self, starting_fen: Optional[str] = None) -> bool:
        """
        Start a new game.
        
        Args:
            starting_fen: Optional FEN to start from (default: starting position)
            
        Returns:
            True if successful
        """
        try:
            if starting_fen:
                self.game.set_fen(starting_fen)
                print(f"Starting game from position: {starting_fen}")
            else:
                self.game = GameState(self.engine, self.engine_plays_white)
                print("Starting new game from initial position")
            
            self.move_history = []
            self.last_frame_timestamp = 0
            
            print("Current board:")
            self.game.print_board()
            
            # If engine plays white, make first move
            if self.engine_plays_white:
                print("\nEngine is White, making first move...")
                self.handle_engine_move()
            else:
                # Show move suggestion for player's first move
                print("\nYou are White, it's your turn to move!")
                self._show_move_suggestion()
            
            self._save_game_state()
            return True
            
        except Exception as e:
            logger.error(f"Error starting new game: {e}")
            print(f"[ERROR] Failed to start game: {e}")
            return False
    
    def handle_engine_move(self) -> bool:
        """
        Get and execute the engine's move.
        
        Returns:
            True if move was made, False otherwise
        """
        try:
            if self.game.board.is_game_over():
                print("[GAME OVER] Game has ended")
                return False
            
            move_uci = self.game.get_engine_move()
            if not move_uci:
                print("[ERROR] Engine could not find a move")
                return False
            
            algebraic = self.game.get_algebraic(move_uci)
            is_cap, is_ep = GameState.classify_move(move_uci, self.game.board)
            
            print(f"\n[ENGINE] Engine's move: {move_uci} ({algebraic})")
            if is_cap:
                print("  [INFO] This is a capture")
            if is_ep:
                print("  [INFO] This is en passant")
            
            # Execute the move
            by_white = self.engine_plays_white
            if self.game.offer_move(move_uci, by_white=by_white):
                self.move_history.append(move_uci)
                
                # Show evaluation
                eval_score = self.engine.get_evaluation(self.game.board)
                if eval_score is not None:
                    print(f"  [EVAL] Position evaluation: {eval_score:+.2f}")
                
                print("\nCurrent board after engine's move:")
                self.game.print_board()
                
                # Check for game over
                if self.game.board.is_game_over():
                    self._handle_game_over()
                else:
                    # Show move suggestion for player's next move
                    print("\nIt's your turn to move!")
                    self._show_move_suggestion()
                
                self._save_game_state()
                return True
            else:
                print("[ERROR] Engine's move was rejected")
                return False
                
        except Exception as e:
            logger.error(f"Error handling engine move: {e}")
            print(f"[ERROR] Failed to execute engine move: {e}")
            return False
    
    def process_detected_frame(self, frame_data: Dict[str, Any]) -> bool:
        """
        Process a frame from the vision system.
        
        Args:
            frame_data: Dictionary containing frame processing results
            
        Returns:
            True if processing was successful
        """
        try:
            if not frame_data.get('success', False):
                print("[ERROR] Frame processing failed")
                print(f"  Error: {frame_data.get('error_message', 'Unknown error')}")
                return False
            
            # Extract FEN
            detected_fen = frame_data.get('piece_fen')
            if not detected_fen:
                print("[ERROR] No FEN detected in frame")
                return False
            
            # Show frame info
            import datetime
            timestamp = frame_data.get('timestamp', 0)
            frame_time = datetime.datetime.fromtimestamp(timestamp).strftime('%H:%M:%S')
            
            print(f"\n[FRAME RECEIVED] Captured at {frame_time}")
            print(f"  Frame path: {frame_data.get('frame_path', 'unknown')}")
            print(f"  Detection method: {frame_data.get('detection_method', 'unknown')}")
            print(f"  Detected FEN: {detected_fen}")
            print(f"  Corners used: {frame_data.get('corners', [])}")
            
            # Check if fallback mechanism was used
            if frame_data.get('pawn_fallback_used', False):
                print("  [FALLBACK] Pawn fallback mechanism was activated")
                print("  [INFO] Some pieces were not detected, using initial pawn positions")
            
            # Find the move
            move_uci = GameState.get_move_diff(self.game.board, detected_fen)
            
            if not move_uci:
                print("[ERROR] No legal move found for detected position")
                print("  Make sure the board matches the expected position")
                print("\nExpected board:")
                self.game.print_board()
                
                # If fallback was used, try to handle the situation
                if frame_data.get('pawn_fallback_used', False):
                    print("\n[FALLBACK] Attempting to handle incomplete detection...")
                    return self._handle_fallback_detection(frame_data)
                
                return False
            
            algebraic = self.game.get_algebraic(move_uci)
            is_cap, is_ep = GameState.classify_move(move_uci, self.game.board)
            
            print(f"\n[MOVE DETECTED] {move_uci} ({algebraic})")
            if is_cap:
                print("  [INFO] This is a capture")
            if is_ep:
                print("  [INFO] This is en passant")
            
            # Execute the move
            by_white = not self.engine_plays_white  # Player has opposite color
            if self.game.offer_move(move_uci, by_white=by_white):
                self.move_history.append(move_uci)
                
                print("\nCurrent board after your move:")
                self.game.print_board()
                
                # Check for game over
                if self.game.board.is_game_over():
                    self._handle_game_over()
                    self._save_game_state()
                    return True
                
                # Get engine's response
                print("\n" + "-"*60)
                print("Engine is thinking...")
                time.sleep(0.5)  # Brief pause for readability
                self.handle_engine_move()
                print("-"*60)
                
                self._save_game_state()
                return True
            else:
                print("[ERROR] Move was rejected as illegal")
                return False
                
        except Exception as e:
            logger.error(f"Error processing frame: {e}")
            print(f"[ERROR] Error processing frame: {e}")
            return False
    
    def _show_move_suggestion(self):
        """
        Show the best move suggestion for the player.
        """
        try:
            if self.game.board.is_game_over():
                return
            
            # Get the best move for the current player
            move_uci = self.game.get_engine_move()
            if move_uci:
                algebraic = self.game.get_algebraic(move_uci)
                is_cap, is_ep = GameState.classify_move(move_uci, self.game.board)
                
                print(f"\n[SUGGESTION] Best move: {move_uci} ({algebraic})")
                if is_cap:
                    print("  [INFO] This is a capture")
                if is_ep:
                    print("  [INFO] This is en passant")
                
                # Show evaluation if available
                eval_score = self.engine.get_evaluation(self.game.board)
                if eval_score is not None:
                    if eval_score > 0:
                        print(f"  [EVAL] Position evaluation: +{eval_score:.2f} (advantage for White)")
                    elif eval_score < 0:
                        print(f"  [EVAL] Position evaluation: {eval_score:.2f} (advantage for Black)")
                    else:
                        print(f"  [EVAL] Position evaluation: {eval_score:.2f} (equal position)")
                
                print("  [HINT] Make this move on the physical board and press 's' to capture")
            else:
                print("\n[SUGGESTION] No move available (game might be over)")
                
        except Exception as e:
            logger.error(f"Error showing move suggestion: {e}")
            print(f"[ERROR] Could not get move suggestion: {e}")
    
    def _handle_fallback_detection(self, frame_data: Dict[str, Any]) -> bool:
        """
        Handle fallback detection when piece recognition is incomplete.
        
        Args:
            frame_data: Frame data with fallback information
            
        Returns:
            True if fallback handling was successful
        """
        try:
            print("[FALLBACK] Handling incomplete piece detection...")
            
            # Get the fallback FEN
            detected_fen = frame_data.get('piece_fen')
            if not detected_fen:
                print("[FALLBACK ERROR] No fallback FEN available")
                return False
            
            # Check if this is a reasonable position
            try:
                test_board = chess.Board(detected_fen)
                print(f"[FALLBACK] Using fallback position: {detected_fen}")
                
                # Try to find a move from current position to fallback position
                move_uci = GameState.get_move_diff(self.game.board, detected_fen)
                
                if move_uci:
                    print(f"[FALLBACK] Found move: {move_uci}")
                    algebraic = self.game.get_algebraic(move_uci)
                    print(f"[FALLBACK] Move: {move_uci} ({algebraic})")
                    
                    # Execute the move
                    by_white = not self.engine_plays_white
                    if self.game.offer_move(move_uci, by_white=by_white):
                        self.move_history.append(move_uci)
                        print("\n[FALLBACK] Move executed successfully")
                        print("Current board after fallback move:")
                        self.game.print_board()
                        
                        # Check for game over
                        if self.game.board.is_game_over():
                            self._handle_game_over()
                            self._save_game_state()
                            return True
                        
                        # Get engine's response
                        print("\n" + "-"*60)
                        print("Engine is thinking...")
                        time.sleep(0.5)
                        self.handle_engine_move()
                        print("-"*60)
                        
                        self._save_game_state()
                        return True
                    else:
                        print("[FALLBACK ERROR] Move was rejected as illegal")
                        return False
                else:
                    print("[FALLBACK] No legal move found to reach fallback position")
                    print("[FALLBACK] This might indicate a detection error")
                    return False
                    
            except Exception as e:
                print(f"[FALLBACK ERROR] Invalid fallback FEN: {e}")
                return False
                
        except Exception as e:
            logger.error(f"Error in fallback detection handling: {e}")
            print(f"[FALLBACK ERROR] {e}")
            return False
    
    def _handle_game_over(self):
        """Handle game over conditions."""
        result = self.game.board.result()
        print("\n" + "="*60)
        print("    GAME OVER")
        print("="*60)
        
        if self.game.board.is_checkmate():
            winner = "White" if self.game.board.turn == chess.BLACK else "Black"
            print(f"Checkmate! {winner} wins!")
        elif self.game.board.is_stalemate():
            print("Stalemate! Game is a draw.")
        elif self.game.board.is_insufficient_material():
            print("Draw by insufficient material.")
        elif self.game.board.is_fifty_moves():
            print("Draw by fifty-move rule.")
        elif self.game.board.is_repetition():
            print("Draw by threefold repetition.")
        else:
            print(f"Game over. Result: {result}")
        
        print(f"\nFinal position FEN: {self.game.get_fen()}")
        print(f"Move history: {' '.join(self.move_history)}")
        print("\nPGN:")
        print(self.game.get_pgn())
        print("="*60)
    
    def _save_game_state(self):
        """Save current game state to file."""
        try:
            game_state = {
                'fen': self.game.get_fen(),
                'move_history': self.move_history,
                'engine_plays_white': self.engine_plays_white,
                'is_game_over': self.game.board.is_game_over(),
                'result': self.game.board.result() if self.game.board.is_game_over() else None,
                'timestamp': time.time(),
                'pgn': self.game.get_pgn()
            }
            
            with open(self.game_state_file, 'w') as f:
                json.dump(game_state, f, indent=2)
            
            logger.debug("Game state saved")
            
        except Exception as e:
            logger.error(f"Failed to save game state: {e}")
    
    def load_game_state(self) -> bool:
        """Load game state from file."""
        try:
            if not self.game_state_file.exists():
                return False
            
            with open(self.game_state_file, 'r') as f:
                game_state = json.load(f)
            
            # Restore game state
            fen = game_state.get('fen')
            if fen:
                self.game.set_fen(fen)
            
            self.move_history = game_state.get('move_history', [])
            self.engine_plays_white = game_state.get('engine_plays_white', False)
            
            print("[SUCCESS] Game state loaded")
            print(f"Position: {fen}")
            print(f"Moves played: {len(self.move_history)}")
            
            # Show who plays what
            if self.engine_plays_white:
                print("YOU play as: BLACK (your turn)" if not self.game.board.turn else "STOCKFISH plays as: WHITE (engine's turn)")
            else:
                print("YOU play as: WHITE (your turn)" if self.game.board.turn else "STOCKFISH plays as: BLACK (engine's turn)")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to load game state: {e}")
            return False
    
    def check_for_new_frame(self) -> bool:
        """
        Check for and process new frame data from vision system.
        
        Returns:
            True if new frame was processed
        """
        try:
            if not self.frame_data_file.exists():
                return False
            
            # Read frame data
            with open(self.frame_data_file, 'r') as f:
                frame_data = json.load(f)
            
            # Use enhanced integration to process frame
            if self.enhanced_integration:
                processing_results = self.enhanced_integration.process_frame_data(frame_data)
                
                if processing_results['success']:
                    print(f"[SUCCESS] Frame processed - Method: {processing_results['method_used']}")
                    if processing_results['move_detected']:
                        print(f"[MOVE] Move detected: {processing_results['move_uci']}")
                        print(f"[CONFIDENCE] {processing_results['confidence']:.2f}")
                        # Update the game state with the detected move
                        self.game.board = self.enhanced_integration.board
                        self.game.fen = self.enhanced_integration.board.fen()
                    if processing_results['fallback_active']:
                        print("[FALLBACK] Using fallback detection")
                    return True
                else:
                    print(f"[ERROR] Frame processing failed: {processing_results['error_message']}")
                    return False
            else:
                # Fallback to old method
                timestamp = frame_data.get('timestamp', 0)
                if timestamp <= self.last_frame_timestamp:
                    return False
                
                self.last_frame_timestamp = timestamp
                
                # Process the frame
                return self.process_detected_frame(frame_data)
            
        except Exception as e:
            logger.error(f"Error checking for new frame: {e}")
            return False
    
    def run_interactive_mode(self):
        """Run the interactive gameplay mode."""
        print("\n" + "="*60)
        print("    INTERACTIVE GAMEPLAY MODE")
        print("="*60)
        print("Commands:")
        print("  n - Start new game")
        print("  l - Load saved game")
        print("  b - Show current board")
        print("  w - Watch for new frames (auto-process)")
        print("  c - Check for single new frame")
        print("  m - Make manual move (UCI format)")
        print("  e - Get engine suggestion")
        print("  s - Show move suggestion (best move for current player)")
        print("  p - Show PGN")
        print("  q - Quit")
        print("="*60)
        print()
        
        # Try to load existing game
        if self.load_game_state():
            print("\nCurrent board:")
            self.game.print_board()
        
        while True:
            try:
                command = input("\nCommand: ").strip().lower()
                
                if command == 'q':
                    print("Goodbye!")
                    self.engine.stop_engine()
                    break
                    
                elif command == 'n':
                    color = input("Engine plays as (white/black): ").strip().lower()
                    if color in ['white', 'black']:
                        self.engine_plays_white = (color == 'white')
                        self.game = GameState(self.engine, self.engine_plays_white)
                        self.start_new_game()
                    else:
                        print("[ERROR] Invalid color")
                        
                elif command == 'l':
                    if self.load_game_state():
                        self.game.print_board()
                    else:
                        print("[ERROR] No saved game found")
                        
                elif command == 'b':
                    self.game.print_board()
                    if self.game.board.is_game_over():
                        print(f"Game over. Result: {self.game.board.result()}")
                        
                elif command == 'w':
                    print("Watching for new frames... (Press Ctrl+C to stop)")
                    print("Make your move in the other terminal and press 's' to capture")
                    
                    # Show initial move suggestion if it's player's turn
                    if not self.game.board.is_game_over() and not self.game.is_engine_turn():
                        self._show_move_suggestion()
                    
                    try:
                        while True:
                            if self.check_for_new_frame():
                                print("\n[SUCCESS] Frame processed!")
                                if self.game.board.is_game_over():
                                    print("Game is over. Stopping watch mode.")
                                    break
                                
                                # Show move suggestion for next move if it's player's turn
                                if not self.game.board.is_game_over() and not self.game.is_engine_turn():
                                    self._show_move_suggestion()
                                else:
                                    print("\nReady for next move...")
                            time.sleep(0.5)
                    except KeyboardInterrupt:
                        print("\nStopped watching for frames")
                        
                elif command == 'c':
                    if self.check_for_new_frame():
                        print("[SUCCESS] Frame processed")
                    else:
                        print("[INFO] No new frame data available")
                    
                    # Show move suggestion if it's player's turn
                    if not self.game.board.is_game_over() and not self.game.is_engine_turn():
                        self._show_move_suggestion()
                        
                elif command == 'm':
                    move_uci = input("Enter move (UCI format, e.g., e2e4): ").strip()
                    if self.game.offer_move(move_uci):
                        self.move_history.append(move_uci)
                        print("[SUCCESS] Move executed")
                        self.game.print_board()
                        
                        if not self.game.board.is_game_over() and self.game.is_engine_turn():
                            self.handle_engine_move()
                        elif self.game.board.is_game_over():
                            self._handle_game_over()
                        
                        self._save_game_state()
                    else:
                        print("[ERROR] Illegal move")
                        
                elif command == 'e':
                    move_uci = self.game.get_engine_move()
                    if move_uci:
                        algebraic = self.game.get_algebraic(move_uci)
                        eval_score = self.engine.get_evaluation(self.game.board)
                        print(f"[ENGINE SUGGESTION] {move_uci} ({algebraic})")
                        if eval_score is not None:
                            print(f"  Evaluation: {eval_score:+.2f}")
                    else:
                        print("[ERROR] No move available")
                        
                elif command == 's':
                    self._show_move_suggestion()
                        
                elif command == 'p':
                    print("\nPGN:")
                    print(self.game.get_pgn())
                    
                else:
                    print("[ERROR] Unknown command")
                    
            except KeyboardInterrupt:
                print("\nGoodbye!")
                self.engine.stop_engine()
                break
            except Exception as e:
                logger.error(f"Error in interactive mode: {e}")
                print(f"[ERROR] {e}")


def main():
    """Main function."""
    try:
        print("="*80)
        print("    CHESS GAMEPLAY SYSTEM")
        print("="*80)
        print()
        
        # Initialize game manager
        manager = GameManager(
            stockfish_skill=10,
            search_depth=15,
            engine_plays_white=False  # Default, can be changed in interactive mode
        )
        
        # Run interactive mode
        manager.run_interactive_mode()
        
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        print(f"[ERROR] Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
