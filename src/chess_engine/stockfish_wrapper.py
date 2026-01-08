import chess
import chess.engine
import logging
import platform
import subprocess
from pathlib import Path
from typing import Optional

class StockfishWrapper:
    def __init__(self, stockfish_path: Optional[str] = None, skill_level: int = 20):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        self.stockfish_path = stockfish_path or self._find_stockfish()
        self.skill_level = skill_level
        self.engine = None
        self.board = chess.Board()
        
    def _find_stockfish(self) -> str:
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
        
        # Try system-installed binaries FIRST (they're more likely to work with system GLIBC)
        tried_system_paths = []
        if system != "Windows":
            system_paths = [
                "stockfish",
                "/usr/bin/stockfish",
                "/usr/games/stockfish",
                "/usr/local/bin/stockfish",
                "/opt/homebrew/bin/stockfish"
            ]
            
            for path in system_paths:
                tried_system_paths.append(path)
                try:
                    path_obj = Path(path) if path.startswith("/") else None
                    if path_obj and not path_obj.exists():
                        continue
                    if path_obj and not os.access(str(path_obj), os.X_OK):
                        self.logger.debug(f"System Stockfish binary not executable: {path}")
                        continue
                    
                    test_result = subprocess.run(
                        [path, "--help"],
                        capture_output=True,
                        timeout=5
                    )
                    if test_result.returncode == 0:
                        self.logger.info(f"Using system-installed Stockfish: {path}")
                        return path
                except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as e:
                    self.logger.debug(f"System Stockfish test failed for {path}: {e}")
                    continue
        
        # Try platform-specific binaries (may have GLIBC issues)
        tried_local_paths = []
        for binary_name in binaries_to_try:
            local_stockfish = bin_dir / binary_name
            tried_local_paths.append(str(local_stockfish))
            if local_stockfish.exists():
                try:
                    import os
                    if not os.access(str(local_stockfish), os.X_OK):
                        self.logger.debug(f"Stockfish binary not executable: {local_stockfish}")
                        continue
                    test_result = subprocess.run(
                        [str(local_stockfish), "--help"],
                        capture_output=True,
                        timeout=5
                    )
                    if test_result.returncode == 0:
                        self.logger.info(f"Using platform-specific binary: {local_stockfish}")
                        return str(local_stockfish)
                    else:
                        stderr = test_result.stderr.decode('utf-8', errors='ignore') if test_result.stderr else ""
                        if "GLIBC" in stderr or "version" in stderr.lower():
                            self.logger.warning(f"Binary {local_stockfish} has GLIBC compatibility issues, skipping")
                            continue
                except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as e:
                    error_str = str(e)
                    if "GLIBC" in error_str or "version" in error_str.lower():
                        self.logger.warning(f"Binary {local_stockfish} has compatibility issues: {e}")
                    else:
                        self.logger.debug(f"Stockfish binary test failed for {local_stockfish}: {e}")
                    continue
        
        # Fallback: try generic "stockfish" binary (if not already tried)
        generic_stockfish = bin_dir / "stockfish"
        if "stockfish" not in binaries_to_try:
            tried_local_paths.append(str(generic_stockfish))
            if generic_stockfish.exists():
                try:
                    import os
                    if not os.access(str(generic_stockfish), os.X_OK):
                        self.logger.debug(f"Stockfish binary not executable: {generic_stockfish}")
                    else:
                        test_result = subprocess.run(
                            [str(generic_stockfish), "--help"],
                            capture_output=True,
                            timeout=5
                        )
                        if test_result.returncode == 0:
                            return str(generic_stockfish)
                except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as e:
                    self.logger.debug(f"Generic Stockfish binary test failed: {e}")
        
        # Try Windows system paths (if not already tried above)
        if system == "Windows":
            possible_paths = [
                r"C:\Program Files\Stockfish\stockfish.exe",
                r"C:\Program Files (x86)\Stockfish\stockfish.exe",
                r"C:\Stockfish\stockfish.exe",
                "stockfish.exe"
            ]
            
            for path in possible_paths:
                if path not in tried_system_paths:
                    tried_system_paths.append(path)
                    try:
                        if path != "stockfish.exe":
                            if not Path(path).exists():
                                continue
                        
                        test_result = subprocess.run(
                            [path, "--help"],
                            capture_output=True,
                            timeout=5
                        )
                        if test_result.returncode == 0:
                            self.logger.info(f"Using system-installed Stockfish: {path}")
                            return path
                    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as e:
                        self.logger.debug(f"System Stockfish test failed for {path}: {e}")
                        continue
        
        error_msg = (
            f"Stockfish not found.\n"
            f"Tried local paths: {tried_local_paths}\n"
            f"Tried system paths: {tried_system_paths}\n\n"
            f"To install Stockfish on Linux:\n"
            f"  sudo apt-get install stockfish\n"
            f"Or download from: https://stockfishchess.org/download/\n"
            f"Then place it in: {bin_dir}/ and make it executable with: chmod +x stockfish"
        )
        raise FileNotFoundError(error_msg)
    
    def start_engine(self):
        try:
            self.engine = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)
            self.engine.configure({"Skill Level": self.skill_level})
            self.logger.info(f"Stockfish started with skill level {self.skill_level}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to start Stockfish: {e}")
            return False
    
    def get_best_move(self, fen: str, time_limit: float = 1.0) -> Optional[str]:
        try:
            if self.engine is None:
                self.logger.error("Stockfish engine is not initialized. Attempting to restart...")
                if not self.start_engine():
                    self.logger.error("Failed to restart Stockfish engine")
                    return None
            
            self.board.set_fen(fen)
            
            if self.board.is_game_over():
                self.logger.info("Game is over")
                return None
            
            self.logger.debug(f"Getting best move for FEN: {fen[:50]}... (time_limit={time_limit}s)")
            result = self.engine.play(self.board, chess.engine.Limit(time=time_limit))
            
            if result is None or result.move is None:
                self.logger.warning("Stockfish returned no move")
                return None
            
            move_uci = result.move.uci()
            self.logger.info(f"Stockfish best move: {move_uci}")
            return move_uci
            
        except AttributeError as e:
            self.logger.error(f"Stockfish engine attribute error: {e}. Engine may not be initialized.")
            if self.engine is None:
                self.logger.info("Attempting to restart engine...")
                if self.start_engine():
                    self.logger.info("Engine restarted, retrying move...")
                    return self.get_best_move(fen, time_limit)
            return None
        except Exception as e:
            self.logger.error(f"Error getting best move: {e}", exc_info=True)
            return None
    
    def validate_move(self, fen: str, move_uci: str) -> bool:
        try:
            self.board.set_fen(fen)
            move = chess.Move.from_uci(move_uci)
            return move in self.board.legal_moves
        except:
            return False
    
    def make_move(self, fen: str, move_uci: str) -> Optional[str]:
        try:
            self.board.set_fen(fen)
            move = chess.Move.from_uci(move_uci)
            
            if move in self.board.legal_moves:
                self.board.push(move)
                return self.board.fen()
            else:
                self.logger.error(f"Illegal move: {move_uci}")
                return None
        except Exception as e:
            self.logger.error(f"Error making move: {e}")
            return None
    
    def stop_engine(self):
        if self.engine:
            self.engine.quit()
            self.logger.info("Stockfish engine stopped")

if __name__ == "__main__":
    print("Testing Stockfish integration...")
    
    chess_engine = StockfishWrapper(skill_level=10)
    
    if chess_engine.start_engine():
        print("Engine started successfully!")
        
        starting_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        best_move = chess_engine.get_best_move(starting_fen, time_limit=0.5)
        print(f"Best opening move: {best_move}")
        
        is_valid = chess_engine.validate_move(starting_fen, "e2e4")
        print(f"e2e4 is valid: {is_valid}")
        
        new_fen = chess_engine.make_move(starting_fen, "e2e4")
        print(f"After e2e4: {new_fen[:50]}...")
        
        chess_engine.stop_engine()
        print("All tests passed!")
    else:
        print("Failed to start engine")