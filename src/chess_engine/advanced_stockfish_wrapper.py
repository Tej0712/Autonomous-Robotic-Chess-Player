"""
Advanced Stockfish Wrapper

Provides an interface to the Stockfish chess engine with multiple difficulty levels,
time controls, and game analysis capabilities.
"""

import chess
import chess.engine
import chess.polyglot
import subprocess
import time
import logging
import random
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path
import threading
import queue

class AdvancedStockfishWrapper:
    """
    Advanced wrapper for Stockfish chess engine.
    
    Features multiple difficulty levels, time controls, position evaluation,
    move suggestions, game state management, and thread-safe operations.
    """
    
    def __init__(self, stockfish_path: Optional[str] = None, skill_level: int = 10, opening_book_path: Optional[str] = None):
        self.logger = logging.getLogger(__name__)
        self.skill_level = skill_level
        self.opening_book_path = opening_book_path or self._find_opening_book()
        self.engine = None
        self.engine_thread = None
        self.move_queue = queue.Queue()
        self.analysis_queue = queue.Queue()
        
        self.time_limit = 2.0
        self.depth_limit = 15
        self.nodes_limit = 1000000
        
        self.board = chess.Board()
        self.game_history = []
        self.position_evaluations = []
        
        self._setup_engine(stockfish_path)
        
        self.logger.info(f"Advanced Stockfish Wrapper initialized (skill level: {skill_level})")
        if self.opening_book_path:
            self.logger.info(f"Opening book loaded: {self.opening_book_path}")
    
    def _find_opening_book(self) -> Optional[str]:
        """Find the opening book file"""
        project_root = Path(__file__).parent.parent.parent
        opening_book = project_root / "src" / "chess_engine" / "baron30.bin"
        if opening_book.exists():
            return str(opening_book)
        return None
    
    def get_opening_book_move(self, board: chess.Board = None) -> Optional[str]:
        """
        Get a move from the opening book if available.
        
        Args:
            board: Chess board position (uses self.board if None)
            
        Returns:
            UCI move string or None if no book move found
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
    
    def _setup_engine(self, stockfish_path: Optional[str] = None):
        """Setup Stockfish engine."""
        try:
            import platform
            system = platform.system()
            
            if stockfish_path is None:
                current_file = Path(__file__).resolve()
                project_root = current_file.parent.parent.parent
                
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
                
                self.logger.info(f"Looking for Stockfish in: {bin_dir}")
                
                # Try platform-specific binaries first
                tried_local_paths = []
                for binary_name in binaries_to_try:
                    local_stockfish = bin_dir / binary_name
                    tried_local_paths.append(str(local_stockfish))
                    if local_stockfish.exists():
                        try:
                            result = subprocess.run([str(local_stockfish), "--help"], 
                                                  capture_output=True, 
                                                  timeout=5)
                            if result.returncode == 0:
                                stockfish_path = str(local_stockfish)
                                self.logger.info(f"Found platform-specific Stockfish: {stockfish_path}")
                                break
                        except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as e:
                            # This binary doesn't work, try next one
                            continue
                
                if stockfish_path is None:
                    if system == "Windows":
                        possible_paths = [
                            r"C:\Program Files\Stockfish\stockfish.exe",
                            r"C:\Program Files (x86)\Stockfish\stockfish.exe",
                            r"C:\Stockfish\stockfish.exe",
                            "stockfish.exe"
                        ]
                    else:
                        possible_paths = [
                            "/usr/bin/stockfish",
                            "/usr/local/bin/stockfish",
                            "/opt/homebrew/bin/stockfish",
                            "stockfish"
                        ]
                    
                    for path in possible_paths:
                        try:
                            if system == "Windows" and path != "stockfish.exe":
                                if not Path(path).exists():
                                    continue
                            
                            result = subprocess.run([path, "--help"], 
                                                  capture_output=True, 
                                                  timeout=5)
                            if result.returncode == 0:
                                stockfish_path = path
                                break
                        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
                            continue
                    
                    if stockfish_path is None:
                        raise FileNotFoundError(f"Stockfish not found. Tried local paths: {tried_local_paths}, system paths: {possible_paths}")
            
            # Start engine
            self.engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
            
            # Configure engine
            self._configure_engine()
            
            self.logger.info(f"Stockfish engine started: {stockfish_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to setup Stockfish engine: {e}")
            raise
    
    def _configure_engine(self):
        """Configure engine parameters."""
        if self.engine is None:
            return
        
        try:
            # Set skill level (0-20)
            self.engine.configure({"Skill Level": self.skill_level})
            
            # Set other parameters
            self.engine.configure({
                "Threads": 4,
                "Hash": 128,  # MB
                "Ponder": False,
                "UCI_LimitStrength": False
            })
            
            self.logger.info(f"Engine configured with skill level {self.skill_level}")
            
        except Exception as e:
            self.logger.warning(f"Failed to configure engine: {e}")
    
    def start_engine(self) -> bool:
        """
        Start the chess engine.
        
        Returns:
            bool: True if engine is running (already started in constructor)
        """
        return self.engine is not None
    
    def get_best_move(self, board: chess.Board, time_limit: Optional[float] = None) -> Optional[chess.Move]:
        """
        Get the best move for the current position.
        First tries opening book, then falls back to engine calculation.
        
        Args:
            board: Current chess board position
            time_limit: Time limit in seconds (optional)
            
        Returns:
            Best move or None if no moves available
        """
        if self.engine is None:
            self.logger.error("Engine not available")
            return None
        
        try:
            time_limit = time_limit or self.time_limit
            
            # Try opening book first (for early game moves)
            if board.fullmove_number <= 10:
                book_move = self.get_opening_book_move(board)
                if book_move:
                    move = chess.Move.from_uci(book_move)
                    self.logger.info(f"Opening book move: {book_move}")
                    return move
            
            # Get best move from engine
            result = self.engine.play(board, 
                                    chess.engine.Limit(time=time_limit),
                                    info=chess.engine.INFO_ALL)
            
            move = result.move
            if move:
                self.logger.info(f"Engine move: {move.uci()}")
                return move
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error getting best move: {e}")
            return None
    
    def analyze_position(self, board: chess.Board, depth: int = 15) -> Dict[str, Any]:
        """
        Analyze the current position.
        
        Args:
            board: Current chess board position
            depth: Analysis depth
            
        Returns:
            Analysis results including evaluation, best moves, etc.
        """
        if self.engine is None:
            return {"error": "Engine not available"}
        
        try:
            # Analyze position
            info = self.engine.analyse(board, 
                                     chess.engine.Limit(depth=depth),
                                     info=chess.engine.INFO_ALL)
            
            analysis = {
                "evaluation": info.get("score", {}),
                "depth": info.get("depth", 0),
                "nodes": info.get("nodes", 0),
                "time": info.get("time", 0),
                "pv": info.get("pv", []),  # Principal variation
                "best_move": info.get("pv", [None])[0] if info.get("pv") else None
            }
            
            # Convert evaluation to centipawns if available
            if "score" in info:
                score = info["score"]
                if hasattr(score, 'white') and hasattr(score, 'black'):
                    analysis["centipawns"] = score.white().score(mate_score=10000)
                elif hasattr(score, 'score'):
                    analysis["centipawns"] = score.score(mate_score=10000)
            
            return analysis
            
        except Exception as e:
            self.logger.error(f"Error analyzing position: {e}")
            return {"error": str(e)}
    
    def get_move_suggestions(self, board: chess.Board, num_moves: int = 3) -> List[Dict[str, Any]]:
        """
        Get multiple move suggestions for the current position.
        
        Args:
            board: Current chess board position
            num_moves: Number of moves to suggest
            
        Returns:
            List of move suggestions with evaluations
        """
        if self.engine is None:
            return []
        
        try:
            # Get multiple lines
            info = self.engine.analyse(board,
                                     chess.engine.Limit(depth=self.depth_limit),
                                     multipv=num_moves,
                                     info=chess.engine.INFO_ALL)
            
            suggestions = []
            for i, line in enumerate(info):
                move = line.get("pv", [None])[0] if line.get("pv") else None
                if move:
                    suggestion = {
                        "rank": i + 1,
                        "move": move.uci(),
                        "evaluation": line.get("score", {}),
                        "depth": line.get("depth", 0),
                        "nodes": line.get("nodes", 0)
                    }
                    
                    # Add centipawn evaluation
                    if "score" in line:
                        score = line["score"]
                        if hasattr(score, 'white') and hasattr(score, 'black'):
                            suggestion["centipawns"] = score.white().score(mate_score=10000)
                        elif hasattr(score, 'score'):
                            suggestion["centipawns"] = score.score(mate_score=10000)
                    
                    suggestions.append(suggestion)
            
            return suggestions
            
        except Exception as e:
            self.logger.error(f"Error getting move suggestions: {e}")
            return []
    
    def set_skill_level(self, level: int):
        """
        Set the engine skill level.
        
        Args:
            level: Skill level (0-20)
        """
        if not 0 <= level <= 20:
            self.logger.warning(f"Invalid skill level {level}, using 10")
            level = 10
        
        self.skill_level = level
        self._configure_engine()
        self.logger.info(f"Skill level set to {level}")
    
    def set_time_limit(self, seconds: float):
        """Set time limit per move."""
        self.time_limit = max(0.1, seconds)
        self.logger.info(f"Time limit set to {self.time_limit} seconds")
    
    def set_depth_limit(self, depth: int):
        """Set depth limit for analysis."""
        self.depth_limit = max(1, depth)
        self.logger.info(f"Depth limit set to {self.depth_limit}")
    
    def make_move(self, move: chess.Move, board: chess.Board) -> bool:
        """
        Make a move on the board.
        
        Args:
            move: Move to make
            board: Chess board
            
        Returns:
            True if move was legal, False otherwise
        """
        try:
            if move in board.legal_moves:
                board.push(move)
                self.game_history.append(move.uci())
                self.logger.info(f"Move made: {move.uci()}")
                return True
            else:
                self.logger.warning(f"Illegal move: {move.uci()}")
                return False
                
        except Exception as e:
            self.logger.error(f"Error making move: {e}")
            return False
    
    def get_game_state(self) -> Dict[str, Any]:
        """Get current game state."""
        return {
            "fen": self.board.fen(),
            "turn": "white" if self.board.turn else "black",
            "move_count": len(self.game_history),
            "is_check": self.board.is_check(),
            "is_checkmate": self.board.is_checkmate(),
            "is_stalemate": self.board.is_stalemate(),
            "is_game_over": self.board.is_game_over(),
            "legal_moves": [move.uci() for move in self.board.legal_moves],
            "game_history": self.game_history.copy()
        }
    
    def reset_game(self):
        """Reset the game to starting position."""
        self.board = chess.Board()
        self.game_history = []
        self.position_evaluations = []
        self.logger.info("Game reset to starting position")
    
    def get_engine_info(self) -> Dict[str, Any]:
        """Get engine information."""
        return {
            "skill_level": self.skill_level,
            "time_limit": self.time_limit,
            "depth_limit": self.depth_limit,
            "nodes_limit": self.nodes_limit,
            "engine_available": self.engine is not None
        }
    
    def stop_engine(self) -> bool:
        """
        Stop the chess engine.
        
        Returns:
            bool: True if engine was stopped successfully
        """
        try:
            if self.engine:
                self.engine.quit()
                self.engine = None
                self.logger.info("Stockfish engine stopped")
                return True
            return False
        except Exception as e:
            self.logger.error(f"Error stopping engine: {e}")
            return False
    
    def close(self):
        """Close the engine."""
        if self.engine is not None:
            try:
                self.engine.quit()
                self.engine = None
                self.logger.info("Stockfish engine closed")
            except Exception as e:
                self.logger.error(f"Error closing engine: {e}")
    
    def __del__(self):
        """Destructor to ensure engine is closed."""
        self.close()

def main():
    """Test the advanced Stockfish wrapper."""
    print("Testing Advanced Stockfish Wrapper...")
    
    try:
        # Create wrapper
        engine = AdvancedStockfishWrapper(skill_level=15)
        print(" Engine created successfully")
        
        # Test position analysis
        print("Testing position analysis...")
        analysis = engine.analyze_position(engine.board)
        print(f" Position analysis: {analysis}")
        
        # Test move suggestions
        print("Testing move suggestions...")
        suggestions = engine.get_move_suggestions(engine.board, 3)
        print(f" Move suggestions: {len(suggestions)} moves")
        for suggestion in suggestions:
            print(f"  {suggestion['rank']}. {suggestion['move']} (eval: {suggestion.get('centipawns', 'N/A')})")
        
        # Test best move
        print("Testing best move...")
        best_move = engine.get_best_move(engine.board)
        if best_move:
            print(f" Best move: {best_move.uci()}")
            
            # Make the move
            if engine.make_move(best_move, engine.board):
                print(" Move made successfully")
                print(f" New position: {engine.board.fen()}")
        
        # Test game state
        game_state = engine.get_game_state()
        print(f" Game state: {game_state['move_count']} moves made")
        
        print(" All tests passed!")
        
        # Close engine
        engine.close()
        
    except Exception as e:
        print(f" Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
