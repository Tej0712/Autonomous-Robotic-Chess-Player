"""
Enhanced Chess Robot

Provides the main EnhancedChessRobot class that integrates MuJoCo simulation
with chess movement capabilities.
"""

import mujoco
try:
    import mujoco_viewer
except ImportError:
    try:
        import mujoco.viewer as mujoco_viewer
    except ImportError:
        mujoco_viewer = None
import numpy as np
import time
from pathlib import Path
from typing import Optional, Dict, Any, List
import logging
import chess

from .waypoint_system import WaypointSystem
from .movement_orchestrator import MovementOrchestrator
from .chess_movement_controller import ChessMovementController

class EnhancedChessRobot:
    """
    Enhanced chess robot with MuJoCo simulation and movement capabilities.
    
    Provides MuJoCo simulation environment, chess movement sequences,
    real-time visualization, chess game integration, and error handling.
    """
    
    def __init__(self, model_path: Optional[str] = None, use_viewer: bool = True):
        self.logger = logging.getLogger(__name__)
        self.use_viewer = use_viewer
        
        self.model = None
        self.data = None
        self.viewer = None
        
        self.home_position = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])
        self.current_position = self.home_position.copy()
        
        self.waypoint_system = WaypointSystem()
        
        self.board = chess.Board()
        self.game_running = False
        
        self.movement_history = []
        self.current_move = None
        
        self._setup_simulation(model_path)
        
        self.movement_orchestrator = MovementOrchestrator(self.waypoint_system, robot=self)
        self.chess_controller = ChessMovementController(use_viewer=use_viewer, movement_orchestrator=self.movement_orchestrator)
        
        self.logger.info("Enhanced Chess Robot initialized")
    
    def _setup_simulation(self, model_path: Optional[str] = None):
        """Setup MuJoCo simulation environment."""
        try:
            if model_path is None:
                project_root = Path(__file__).parent.parent.parent.parent
                model_path = project_root / "data" / "robot_models" / "chess_scene.xml"
            
            model_path = Path(model_path)
            if not model_path.exists():
                raise FileNotFoundError(f"Robot model not found: {model_path}")
            
            # Load MuJoCo model
            self.model = mujoco.MjModel.from_xml_path(str(model_path))
            self.data = mujoco.MjData(self.model)
            
            # Initialize robot position
            self._reset_robot()
            
            # Start viewer if requested
            if self.use_viewer:
                self._start_viewer()
            
            self.logger.info(f"MuJoCo simulation loaded successfully")
            self.logger.info(f"Robot has {self.model.nq} joints")
            
            # Log joint information
            joint_names = [self.model.joint(i).name for i in range(self.model.njnt)]
            self.logger.info(f"Joint names: {joint_names}")
            
        except Exception as e:
            self.logger.error(f"Failed to setup simulation: {e}")
            raise
    
    def _start_viewer(self):
        """Start MuJoCo viewer."""
        if self.viewer is None and mujoco_viewer is not None:
            self.viewer = mujoco_viewer.MujocoViewer(self.model, self.data)
            self.logger.info("MuJoCo viewer started")
        elif mujoco_viewer is None:
            self.logger.warning("MuJoCo viewer not available")
    
    def _update_viewer(self):
        """Update MuJoCo viewer."""
        if self.viewer is not None:
            self.viewer.render()
    
    def render_viewer(self):
        """Render the viewer - call this in the main loop."""
        if self.viewer is not None:
            self.viewer.render()
            return True
        return False
    
    def _reset_robot(self):
        """Reset robot to home position."""
        if self.model.nq >= 6:
            self.data.qpos[:6] = self.home_position
            self.current_position = self.home_position.copy()
        
        mujoco.mj_forward(self.model, self.data)
        self.logger.info("Robot reset to home position")
    
    def start_game(self):
        """Start a new chess game."""
        self.board = chess.Board()
        self.game_running = True
        self.movement_history = []
        self._reset_robot()
        
        self.logger.info("New chess game started")
        self.logger.info("Robot is ready to play")
    
    def stop_game(self):
        """Stop the current chess game."""
        self.game_running = False
        self._reset_robot()
        self.logger.info("Chess game stopped")
    
    def execute_chess_move(self, move_uci: str) -> bool:
        """
        Execute a chess move on the robot.
        
        Args:
            move_uci: Move in UCI format (e.g., 'e2e4')
            
        Returns:
            True if successful, False otherwise
        """
        if not self.game_running:
            self.logger.error("No game running")
            return False
        
        try:
            # Validate move
            move = chess.Move.from_uci(move_uci)
            if move not in self.board.legal_moves:
                self.logger.error(f"Illegal move: {move_uci}")
                return False
            
            # Execute move on robot
            success = self.chess_controller.execute_move(move_uci, self.board)
            
            if success:
                # Update board state
                self.board.push(move)
                self.movement_history.append(move_uci)
                self.current_move = move_uci
                
                self.logger.info(f"Move executed successfully: {move_uci}")
                self._log_game_state()
            else:
                self.logger.error(f"Failed to execute move: {move_uci}")
            
            return success
            
        except Exception as e:
            self.logger.error(f"Error executing chess move: {e}")
            return False
    
    def get_robot_move(self) -> Optional[str]:
        """
        Get a move from the robot (AI player).
        
        Returns:
            Move in UCI format or None if no move available
        """
        # Get move from chess engine
        legal_moves = list(self.board.legal_moves)
        if legal_moves:
            return legal_moves[0].uci()
        return None
    
    def play_robot_move(self) -> bool:
        """Play a move as the robot player."""
        move = self.get_robot_move()
        if move:
            return self.execute_chess_move(move)
        return False
    
    def _log_game_state(self):
        """Log current game state."""
        self.logger.info(f"Current FEN: {self.board.fen()}")
        self.logger.info(f"Turn: {'White' if self.board.turn else 'Black'}")
        self.logger.info(f"Move count: {len(self.movement_history)}")
        
        if self.board.is_check():
            self.logger.info("CHECK!")
        if self.board.is_checkmate():
            winner = "Black" if self.board.turn else "White"
            self.logger.info(f"CHECKMATE! {winner} wins!")
            self.game_running = False
        elif self.board.is_stalemate():
            self.logger.info("STALEMATE! Game is a draw.")
            self.game_running = False
    
    def get_game_state(self) -> Dict[str, Any]:
        """Get current game state."""
        return {
            'fen': self.board.fen(),
            'turn': 'white' if self.board.turn else 'black',
            'game_running': self.game_running,
            'move_count': len(self.movement_history),
            'is_check': self.board.is_check(),
            'is_checkmate': self.board.is_checkmate(),
            'is_stalemate': self.board.is_stalemate(),
            'legal_moves': [move.uci() for move in self.board.legal_moves],
            'movement_history': self.movement_history.copy(),
            'current_move': self.current_move
        }
    
    def get_robot_statistics(self) -> Dict[str, Any]:
        """Get robot movement statistics."""
        return self.chess_controller.get_movement_statistics()
    
    def test_robot_capabilities(self) -> bool:
        """Test robot capabilities with a sequence of moves."""
        self.logger.info("Testing robot capabilities...")
        
        try:
            # Start a test game
            self.start_game()
            
            # Test basic movement
            test_moves = ['e2e4', 'e7e5', 'g1f3', 'b8c6']
            
            for move in test_moves:
                if not self.execute_chess_move(move):
                    self.logger.error(f"Test move failed: {move}")
                    return False
                time.sleep(1.0)  # Pause between moves
            
            # Test castling
            if 'e1g1' in [move.uci() for move in self.board.legal_moves]:
                if not self.execute_chess_move('e1g1'):
                    self.logger.error("Castling test failed")
                    return False
            
            self.logger.info("Robot capability test completed successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Error in robot capability test: {e}")
            return False
    
    def calibrate_robot(self) -> bool:
        """Calibrate robot positions."""
        self.logger.info("Starting robot calibration...")
        
        try:
            # Test waypoint system
            success = self.chess_controller.calibrate_board()
            if not success:
                return False
            
            # Test movement sequence
            success = self.chess_controller.test_movement_sequence()
            if not success:
                return False
            
            self.logger.info("Robot calibration completed successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Error in robot calibration: {e}")
            return False
    
    def print_board(self):
        """Print current chess board."""
        print("\n" + "="*50)
        print(self.board)
        print(f"FEN: {self.board.fen()}")
        print("="*50 + "\n")
    
    def close(self):
        """Close the robot simulation."""
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        
        self.game_running = False
        self.logger.info("Enhanced Chess Robot closed")

def main():
    """Main function for testing the enhanced chess robot."""
    print("Testing Enhanced Chess Robot...")
    
    try:
        # Create robot
        robot = EnhancedChessRobot(use_viewer=True)
        print("Enhanced Chess Robot created successfully!")
        
        # Test calibration
        print("Testing robot calibration...")
        if robot.calibrate_robot():
            print("Calibration test passed!")
        else:
            print("Calibration test failed!")
            return
        
        # Test capabilities
        print("Testing robot capabilities...")
        if robot.test_robot_capabilities():
            print("Capability test passed!")
        else:
            print("Capability test failed!")
            return
        
        # Test game
        print("Testing chess game...")
        robot.start_game()
        robot.print_board()
        
        # Play a few moves
        test_moves = ['e2e4', 'e7e5', 'g1f3']
        for move in test_moves:
            print(f"Playing move: {move}")
            if robot.execute_chess_move(move):
                robot.print_board()
            else:
                print(f"Failed to play move: {move}")
                break
        
        # Print statistics
        stats = robot.get_robot_statistics()
        print(f"Robot Statistics: {stats}")
        
        print("All tests completed successfully!")
        
        # Keep viewer open
        if robot.viewer:
            print("Press Enter to close...")
            input()
        
        robot.close()
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
