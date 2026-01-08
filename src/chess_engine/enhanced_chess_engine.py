#!/usr/bin/env python3
"""
Enhanced Chess Engine
Combines advanced chess engine features with adaptive gameplay
"""

import chess
import chess.engine
import chess.polyglot
import logging
import random
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime

class EnhancedChessEngine:
    """
    Enhanced chess engine that combines modern chess.engine with opening book support
    and adaptive depth calculation for optimal performance.
    """
    
    def __init__(self, 
                 engine_path: Optional[str] = None, 
                 skill_level: int = 20,
                 search_depth: int = 12,
                 opening_book_path: Optional[str] = None,
                 adaptive_depth: bool = True):
        """
        Initialize the enhanced chess engine.
        
        Args:
            engine_path: Path to Stockfish binary
            skill_level: Engine skill level (0-20)
            search_depth: Base search depth for analysis
            opening_book_path: Path to opening book file
            adaptive_depth: Whether to use adaptive depth based on piece count
        """
        self.engine_path = engine_path or self._find_stockfish()
        self.skill_level = skill_level
        self.base_depth = search_depth
        self.opening_book_path = opening_book_path
        self.adaptive_depth = adaptive_depth
        self.engine = None
        self.board = chess.Board()
        
        # Adaptive depth parameters
        self.min_depth = 8
        self.max_depth = 20
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
    def _find_stockfish(self) -> str:
        """Find Stockfish binary path"""
        import platform
        import subprocess
        
        system = platform.system()
        project_root = Path(__file__).parent.parent.parent
        
        bin_dir = project_root / "bin"
        
        # Try platform-specific binaries first
        platform_binaries = {
            "Linux": ["stockfish_linux", "stockfish"],
            "Darwin": ["stockfish_mac", "stockfish"],
            "Windows": ["stockfish.exe", "stockfish_windows.exe"]
        }
        
        # Get list of binaries to try for this platform
        binaries_to_try = platform_binaries.get(system, ["stockfish"])
        if system == "Windows":
            binaries_to_try.append("stockfish.exe")
        
        # Try platform-specific binaries first
        tried_local_paths = []
        for binary_name in binaries_to_try:
            local_stockfish = bin_dir / binary_name
            tried_local_paths.append(str(local_stockfish))
            if local_stockfish.exists():
                try:
                    test_result = subprocess.run(
                        [str(local_stockfish), "--help"],
                        capture_output=True,
                        timeout=5
                    )
                    if test_result.returncode == 0:
                        self.logger.info(f"Using platform-specific binary: {local_stockfish}")
                        return str(local_stockfish)
                except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as e:
                    # This binary doesn't work, try next one
                    continue
        
        if system == "Windows":
            system_paths = [
                r"C:\Program Files\Stockfish\stockfish.exe",
                r"C:\Program Files (x86)\Stockfish\stockfish.exe",
                r"C:\Stockfish\stockfish.exe",
                "stockfish.exe"
            ]
        else:
            system_paths = [
                "/usr/games/stockfish",
                "/usr/bin/stockfish",
                "/usr/local/bin/stockfish",
                "/opt/homebrew/bin/stockfish",
                "stockfish"
            ]
        
        for path in system_paths:
            try:
                if system == "Windows" and path != "stockfish.exe":
                    if not Path(path).exists():
                        continue
                
                result = subprocess.run([path, "--help"], capture_output=True, timeout=5)
                if result.returncode == 0:
                    return path
            except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
                continue
        
        raise FileNotFoundError(
            f"Stockfish not found. Tried local paths: {tried_local_paths}, system paths: {system_paths}\n"
            f"On Linux, install with: sudo apt-get install stockfish\n"
            f"Or download from: https://stockfishchess.org/download/"
        )
    
    def start_engine(self) -> bool:
        """Start the chess engine"""
        try:
            self.engine = chess.engine.SimpleEngine.popen_uci(self.engine_path)
            self.engine.configure({
                "Skill Level": self.skill_level,
                "Threads": 4,
                "Hash": 128
            })
            self.logger.info(f"Enhanced Stockfish started with skill level {self.skill_level}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to start Stockfish: {e}")
            return False
    
    def stop_engine(self):
        """Stop the chess engine"""
        if self.engine:
            self.engine.quit()
            self.engine = None
    
    def set_position(self, fen: str) -> None:
        """Set the current position using FEN string"""
        self.board.set_fen(fen)
        self.logger.info(f"Position set: {fen}")
    
    def get_adaptive_depth(self, num_pieces: int = None) -> int:
        """
        Calculate adaptive search depth based on piece count.
        Adaptive search depth based on piece count - more pieces = deeper search.
        """
        if not self.adaptive_depth:
            return self.base_depth
            
        if num_pieces is None:
            num_pieces = len(self.board.piece_map())
        
        # Clamped ramp for smooth depth transitions
        scl = (self.min_depth - self.max_depth) / 18.75
        dx = num_pieces - 4
        up = self.max_depth * 1.05
        depth = int(np.clip(scl * dx + up, self.min_depth, self.max_depth))
        
        self.logger.debug(f"Adaptive depth: {depth} (pieces: {num_pieces})")
        return depth
    
    def get_best_move(self, time_limit: float = 1.0, use_adaptive_depth: bool = True) -> Optional[str]:
        """Get the best move from the engine"""
        try:
            if self.board.is_game_over():
                self.logger.info("Game is over")
                return None
            
            # Try opening book first (for early game moves)
            if self.board.fullmove_number <= 10:
                book_move = self.get_book_move(self.board)
                if book_move:
                    self.logger.info(f"Opening book move: {book_move}")
                    return book_move
            
            # Use adaptive depth if enabled
            if use_adaptive_depth:
                depth = self.get_adaptive_depth()
                result = self.engine.play(
                    self.board, 
                    chess.engine.Limit(depth=depth, time=time_limit)
                )
            else:
                result = self.engine.play(
                    self.board, 
                    chess.engine.Limit(time=time_limit)
                )
            
            move_uci = result.move.uci()
            self.logger.info(f"Engine move: {move_uci}")
            return move_uci
            
        except Exception as e:
            self.logger.error(f"Error getting best move: {e}")
            return None
    
    def get_book_move(self, board: chess.Board = None) -> Optional[str]:
        """
        Get a move from the opening book if available.
        Uses chess.polyglot for proper opening book support.
        """
        if not self.opening_book_path or not Path(self.opening_book_path).exists():
            return None
        
        if board is None:
            board = self.board
        
        try:
            with chess.polyglot.open_reader(self.opening_book_path) as reader:
                entries = list(reader.find_all(board))
                if not entries:
                    return None
                
                # Choose move based on weight (higher weight = better move)
                weights = [entry.weight for entry in entries]
                total_weight = sum(weights)
                
                if total_weight == 0:
                    return random.choice(entries).move.uci()
                
                # Weighted random selection
                rand = random.uniform(0, total_weight)
                cumulative = 0
                for entry, weight in zip(entries, weights):
                    cumulative += weight
                    if rand <= cumulative:
                        return entry.move.uci()
                
                # Fallback to random choice
                return random.choice(entries).move.uci()
                
        except Exception as e:
            self.logger.warning(f"Error reading opening book: {e}")
            return None
    
    def analyze_position(self, fen: str = None, depth: int = None) -> Dict[str, Any]:
        """Analyze the current position"""
        try:
            if fen:
                self.set_position(fen)
            
            if depth is None:
                depth = self.get_adaptive_depth() if self.adaptive_depth else self.base_depth
            
            info = self.engine.analyse(
                self.board, 
                chess.engine.Limit(depth=depth)
            )
            
            return {
                "evaluation": info.get("score", None),
                "depth": depth,
                "nodes": info.get("nodes", 0),
                "time": info.get("time", 0),
                "pv": info.get("pv", [])  # Principal variation
            }
            
        except Exception as e:
            self.logger.error(f"Error analyzing position: {e}")
            return {}
    
    def get_evaluation_score(self) -> Optional[float]:
        """Get the current evaluation score from the engine"""
        try:
            info = self.engine.analyse(
                self.board, 
                chess.engine.Limit(depth=1)
            )
            
            score = info.get("score")
            if score is None:
                return None
            
            # Convert to pawn units
            if score.is_mate():
                return 100.0 if score.white() else -100.0
            else:
                return score.white().score() / 100.0
                
        except Exception as e:
            self.logger.error(f"Error getting evaluation: {e}")
            return None
    
    def get_legal_moves(self) -> List[str]:
        """Get all legal moves in UCI format"""
        return [move.uci() for move in self.board.legal_moves]
    
    def make_move(self, move_uci: str) -> bool:
        """Make a move on the board"""
        try:
            move = chess.Move.from_uci(move_uci)
            if move in self.board.legal_moves:
                self.board.push(move)
                self.logger.info(f"Move made: {move_uci}")
                return True
            else:
                self.logger.warning(f"Illegal move: {move_uci}")
                return False
        except Exception as e:
            self.logger.error(f"Error making move {move_uci}: {e}")
            return False
    
    def is_game_over(self) -> bool:
        """Check if the game is over"""
        return self.board.is_game_over()
    
    def get_game_result(self) -> str:
        """Get the game result"""
        if self.board.is_checkmate():
            return "checkmate"
        elif self.board.is_stalemate():
            return "stalemate"
        elif self.board.is_insufficient_material():
            return "insufficient_material"
        elif self.board.is_seventyfive_moves():
            return "seventyfive_moves"
        elif self.board.is_fivefold_repetition():
            return "fivefold_repetition"
        else:
            return "ongoing"
    
    def get_fen(self) -> str:
        """Get current FEN string"""
        return self.board.fen()
    
    def reset(self):
        """Reset the board to starting position"""
        self.board = chess.Board()
        self.logger.info("Board reset to starting position")
    
    def get_move_san(self, move_uci: str) -> str:
        """Convert UCI move to SAN (Standard Algebraic Notation)"""
        try:
            move = chess.Move.from_uci(move_uci)
            return self.board.san(move)
        except Exception as e:
            self.logger.error(f"Error converting move to SAN: {e}")
            return move_uci
    
    def get_board_visualization(self) -> str:
        """Get a text representation of the board"""
        return str(self.board)
    
    def __enter__(self):
        """Context manager entry"""
        self.start_engine()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.stop_engine()
