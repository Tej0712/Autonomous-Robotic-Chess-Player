import mujoco
try:
    import mujoco_viewer
except ImportError:
    import mujoco.viewer as mujoco_viewer
import numpy as np
import time
import chess
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import logging
import threading
import xml.etree.ElementTree as ET

class ChessBoardOnlyEnv:
    """
    Enhanced Chess Board Environment with embedded viewer support
    and thread-safe operations for WebSocket integration
    """
    
    def __init__(self, model_path: Optional[str] = None, use_viewer: bool = True):
        self.logger = logging.getLogger(__name__)
        logging.basicConfig(level=logging.INFO)
        
        self.use_viewer = use_viewer
        self.viewer = None
        self.running = True
        self.viewer_lock = threading.Lock()
        
        # Chess state
        self.chess_board = chess.Board()
        self.piece_positions = {}  # Maps chess squares to MuJoCo body IDs
        
        # MuJoCo state
        self.model = None
        self.data = None
        
        # Initialize MuJoCo environment
        self.setup_chess_environment()
        
    def setup_chess_environment(self):
        """Create a MuJoCo environment with just chess board and pieces"""
        try:
            # Create the XML model
            self.create_chess_board_xml()
            
            # Load the model
            self.model = mujoco.MjModel.from_xml_path("chess_board_only.xml")
            self.data = mujoco.MjData(self.model)
            
            # Initialize chess piece positions
            self.initialize_chess_pieces()
            
            self.logger.info("Chess board environment loaded successfully")
            
            if self.use_viewer:
                self.start_viewer()
                
        except Exception as e:
            self.logger.error(f"Failed to setup chess environment: {e}")
            raise
    
    def create_chess_board_xml(self):
        """Generate MuJoCo XML with enhanced chess board and pieces"""
        xml_content = '''<?xml version="1.0" ?>
<mujoco model="chess_board_only">
    <compiler angle="radian" autolimits="true"/>
    
    <visual>
        <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0.0 0.0 0.0"/>
        <rgba haze="0.15 0.25 0.35 1"/>
        <quality shadowsize="4096"/>
        <map stiffness="700" shadowclip="0.5" zfar="50"/>
    </visual>
    
    <asset>
        <!-- Enhanced chess board textures -->
        <texture name="light_marble" type="2d" builtin="checker" rgb1="0.95 0.90 0.85" rgb2="0.92 0.87 0.82" width="512" height="512"/>
        <texture name="dark_marble" type="2d" builtin="checker" rgb1="0.35 0.25 0.20" rgb2="0.30 0.20 0.15" width="512" height="512"/>
        <texture name="board_frame" type="2d" builtin="gradient" rgb1="0.2 0.1 0.05" rgb2="0.4 0.2 0.1" width="512" height="512"/>
        <texture name="wood_grain" type="2d" builtin="flat" rgb1="0.6 0.4 0.2" width="512" height="512"/>
        
        <!-- Enhanced materials -->
        <material name="light_square" texture="light_marble" rgba="1 1 1 1" shininess="0.8" specular="0.5"/>
        <material name="dark_square" texture="dark_marble" rgba="1 1 1 1" shininess="0.8" specular="0.5"/>
        <material name="board_frame" texture="board_frame" rgba="1 1 1 1" shininess="0.3"/>
        
        <!-- Realistic piece materials -->
        <material name="white_piece" rgba="0.95 0.95 0.90 1" shininess="1.0" specular="0.8" reflectance="0.1"/>
        <material name="black_piece" rgba="0.15 0.15 0.15 1" shininess="1.0" specular="0.6" reflectance="0.05"/>
        
        <!-- Table material -->
        <material name="table_wood" texture="wood_grain" rgba="1 1 1 1" shininess="0.4" specular="0.2"/>
        
        <!-- Environment materials -->
        <material name="ground" rgba="0.4 0.6 0.4 1" shininess="0.1"/>
    </asset>
    
    <worldbody>
        <!-- Enhanced lighting setup -->
        <light pos="1 1 4" dir="-0.3 -0.3 -1" diffuse="0.8 0.8 0.8" specular="0.3 0.3 0.3" cutoff="60"/>
        <light pos="-1 1 3" dir="0.3 -0.3 -1" diffuse="0.6 0.6 0.6" specular="0.2 0.2 0.2" cutoff="60"/>
        <light pos="0 -1 2" dir="0 0.5 -1" diffuse="0.4 0.4 0.4" specular="0.1 0.1 0.1" cutoff="45"/>
        
        <!-- Ground with better material -->
        <geom name="ground" type="plane" size="3 3 0.1" material="ground" pos="0 0 0"/>
        
        <!-- Table for chess board -->
        <body name="table" pos="0 0 0.4">
            <geom name="table_top" type="box" size="0.6 0.6 0.05" material="table_wood" pos="0 0 0"/>
            <geom name="table_leg1" type="cylinder" size="0.03 0.2" material="table_wood" pos="0.5 0.5 -0.25"/>
            <geom name="table_leg2" type="cylinder" size="0.03 0.2" material="table_wood" pos="-0.5 0.5 -0.25"/>
            <geom name="table_leg3" type="cylinder" size="0.03 0.2" material="table_wood" pos="0.5 -0.5 -0.25"/>
            <geom name="table_leg4" type="cylinder" size="0.03 0.2" material="table_wood" pos="-0.5 -0.5 -0.25"/>
        </body>
        
        <!-- Enhanced chess board -->
        <body name="chess_board" pos="0 0 0.47">
            <!-- Board frame -->
            <geom name="board_frame" type="box" size="0.48 0.48 0.03" material="board_frame" pos="0 0 -0.01"/>
            
            <!-- Chess squares with proper alternating pattern -->'''
        
        # Add chess squares with proper coordinates
        for rank in range(8):
            for file in range(8):
                x = (file - 3.5) * 0.1  # 0.1m squares
                y = (3.5 - rank) * 0.1  # Flip Y to match chess board orientation
                square_name = chr(ord('a') + file) + str(rank + 1)
                is_light = (rank + file) % 2 == 0
                material = "light_square" if is_light else "dark_square"
                
                xml_content += f'''
            <geom name="square_{square_name}" type="box" size="0.05 0.05 0.01" 
                  material="{material}" pos="{x} {y} 0.02"/>'''
        
        xml_content += '''
        </body>
'''
        
        # Add realistic chess pieces
        self.add_realistic_chess_pieces(xml_content)
        
        return xml_content
    
    def add_realistic_chess_pieces(self, xml_base):
        """Add realistic chess pieces with proper shapes for each piece type"""
        starting_position = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
        ranks = starting_position.split('/')
        
        xml_pieces = ""
        
        for rank_idx, rank in enumerate(ranks):
            file_idx = 0
            for char in rank:
                if char.isdigit():
                    file_idx += int(char)
                else:
                    square = chr(ord('a') + file_idx) + str(8 - rank_idx)
                    x = (file_idx - 3.5) * 0.1
                    y = (3.5 - rank_idx) * 0.1
                    
                    piece_type = self.get_piece_type(char.lower())
                    piece_color = "white" if char.isupper() else "black"
                    
                    xml_pieces += self.create_piece_xml(square, piece_type, piece_color, x, y)
                    
                    file_idx += 1
        
        # Complete XML
        complete_xml = xml_base + xml_pieces + '''
    </worldbody>
</mujoco>'''
        
        # Write XML file
        with open("chess_board_only.xml", "w") as f:
            f.write(complete_xml)
        
        self.logger.info("Generated chess board only MuJoCo XML")
    
    def create_piece_xml(self, square: str, piece_type: str, color: str, x: float, y: float) -> str:
        """Create XML for individual chess pieces with realistic shapes"""
        z_base = 0.5  # Height above table
        material = f"{color}_piece"
        
        if piece_type == 'pawn':
            return f'''
        <body name="piece_{square}" pos="{x} {y} {z_base + 0.06}">
            <geom name="pawn_base_{square}" type="cylinder" size="0.025 0.02" material="{material}" pos="0 0 -0.04"/>
            <geom name="pawn_body_{square}" type="sphere" size="0.02" material="{material}" pos="0 0 -0.01"/>
            <geom name="pawn_head_{square}" type="sphere" size="0.015" material="{material}" pos="0 0 0.02"/>
            <freejoint name="piece_{square}_joint"/>
        </body>'''
        
        elif piece_type == 'rook':
            return f'''
        <body name="piece_{square}" pos="{x} {y} {z_base + 0.08}">
            <geom name="rook_base_{square}" type="cylinder" size="0.03 0.025" material="{material}" pos="0 0 -0.055"/>
            <geom name="rook_tower_{square}" type="cylinder" size="0.025 0.04" material="{material}" pos="0 0 -0.015"/>
            <geom name="rook_top_{square}" type="cylinder" size="0.027 0.015" material="{material}" pos="0 0 0.025"/>
            <freejoint name="piece_{square}_joint"/>
        </body>'''
        
        elif piece_type == 'knight':
            return f'''
        <body name="piece_{square}" pos="{x} {y} {z_base + 0.09}">
            <geom name="knight_base_{square}" type="cylinder" size="0.03 0.03" material="{material}" pos="0 0 -0.06"/>
            <geom name="knight_neck_{square}" type="capsule" size="0.02 0.05" material="{material}" pos="0 0.01 -0.01" euler="0.3 0 0"/>
            <geom name="knight_head_{square}" type="ellipsoid" size="0.025 0.015 0.03" material="{material}" pos="0 0.03 0.02"/>
            <freejoint name="piece_{square}_joint"/>
        </body>'''
        
        elif piece_type == 'bishop':
            return f'''
        <body name="piece_{square}" pos="{x} {y} {z_base + 0.1}">
            <geom name="bishop_base_{square}" type="cylinder" size="0.03 0.025" material="{material}" pos="0 0 -0.075"/>
            <geom name="bishop_body_{square}" type="capsule" size="0.02 0.06" material="{material}" pos="0 0 -0.015"/>
            <geom name="bishop_top_{square}" type="sphere" size="0.018" material="{material}" pos="0 0 0.045"/>
            <geom name="bishop_cross_{square}" type="box" size="0.003 0.003 0.015" material="{material}" pos="0 0 0.06"/>
            <freejoint name="piece_{square}_joint"/>
        </body>'''
        
        elif piece_type == 'queen':
            return f'''
        <body name="piece_{square}" pos="{x} {y} {z_base + 0.12}">
            <geom name="queen_base_{square}" type="cylinder" size="0.035 0.03" material="{material}" pos="0 0 -0.09"/>
            <geom name="queen_body_{square}" type="capsule" size="0.025 0.08" material="{material}" pos="0 0 -0.01"/>
            <geom name="queen_crown_{square}" type="cylinder" size="0.03 0.02" material="{material}" pos="0 0 0.07"/>
            <geom name="queen_top_{square}" type="sphere" size="0.015" material="{material}" pos="0 0 0.09"/>
            <freejoint name="piece_{square}_joint"/>
        </body>'''
        
        elif piece_type == 'king':
            return f'''
        <body name="piece_{square}" pos="{x} {y} {z_base + 0.13}">
            <geom name="king_base_{square}" type="cylinder" size="0.035 0.035" material="{material}" pos="0 0 -0.095"/>
            <geom name="king_body_{square}" type="capsule" size="0.03 0.09" material="{material}" pos="0 0 -0.005"/>
            <geom name="king_crown_{square}" type="cylinder" size="0.032 0.025" material="{material}" pos="0 0 0.085"/>
            <geom name="king_cross_v_{square}" type="box" size="0.003 0.003 0.02" material="{material}" pos="0 0 0.11"/>
            <geom name="king_cross_h_{square}" type="box" size="0.003 0.015 0.003" material="{material}" pos="0 0 0.12"/>
            <freejoint name="piece_{square}_joint"/>
        </body>'''
        
        return ""
    
    def get_piece_type(self, char: str) -> str:
        """Convert FEN character to piece type name"""
        piece_map = {'p': 'pawn', 'r': 'rook', 'n': 'knight', 'b': 'bishop', 'q': 'queen', 'k': 'king'}
        return piece_map.get(char, 'pawn')
    
    def initialize_chess_pieces(self):
        """Initialize mapping of chess squares to MuJoCo piece bodies with thread safety"""
        self.piece_positions = {}
        
        for rank in range(8):
            for file in range(8):
                square = chr(ord('a') + file) + str(rank + 1)
                body_name = f"piece_{square}"
                
                # Find body ID
                for i in range(self.model.nbody):
                    if self.model.body(i).name == body_name:
                        self.piece_positions[square] = i
                        break
        
        self.logger.info(f"Initialized {len(self.piece_positions)} chess piece positions")
    
    def start_viewer(self):
        """Start MuJoCo viewer with optimal camera settings for chess board"""
        if self.use_viewer and self.viewer is None:
            try:
                with self.viewer_lock:
                    self.viewer = mujoco_viewer.MujocoViewer(self.model, self.data)
                    
                    # Set optimal camera position for chess board viewing
                    self.viewer.cam.distance = 1.8
                    self.viewer.cam.elevation = -30
                    self.viewer.cam.azimuth = 45
                    self.viewer.cam.lookat[0] = 0.0  # Center on chess board
                    self.viewer.cam.lookat[1] = 0.0
                    self.viewer.cam.lookat[2] = 0.5
                
                self.logger.info("Chess board viewer started")
            except Exception as e:
                self.logger.error(f"Viewer failed to start: {e}")
                self.viewer = None
    
    def update_viewer(self):
        """Update the viewer with thread safety"""
        if self.viewer is not None:
            try:
                with self.viewer_lock:
                    if self.viewer and not self.viewer.is_alive:
                        self.viewer = None
                    elif self.viewer:
                        self.viewer.render()
            except Exception as e:
                self.logger.warning(f"Viewer update failed: {e}")
                self.viewer = None
    
    def close_viewer(self):
        """Close the viewer safely"""
        if self.viewer is not None:
            try:
                with self.viewer_lock:
                    if self.viewer:
                        self.viewer.close()
                        self.viewer = None
                self.logger.info("Chess viewer closed")
            except Exception as e:
                self.logger.warning(f"Error closing viewer: {e}")
    
    def update_chess_position(self, fen: str):
        """Update chess piece positions based on FEN string with thread safety"""
        try:
            board = chess.Board(fen)
            self.chess_board = board
            
            # Hide all pieces first by moving them below the table
            for square, body_id in self.piece_positions.items():
                if body_id < len(self.data.xpos):
                    jnt_adr = self.model.body(body_id).jntadr[0]
                    if jnt_adr >= 0 and jnt_adr + 2 < len(self.data.qpos):
                        self.data.qpos[jnt_adr:jnt_adr+3] = [0, 0, -2]
            
            # Position active pieces
            for square_idx in range(64):
                square = chess.square_name(square_idx)
                piece = board.piece_at(square_idx)
                
                if piece and square in self.piece_positions:
                    body_id = self.piece_positions[square]
                    file_idx = ord(square[0]) - ord('a')
                    rank_idx = int(square[1]) - 1
                    
                    x = (file_idx - 3.5) * 0.1
                    y = (3.5 - rank_idx) * 0.1
                    z = 0.5  # Above table surface
                    
                    # Set piece position
                    jnt_adr = self.model.body(body_id).jntadr[0]
                    if jnt_adr >= 0 and jnt_adr + 2 < len(self.data.qpos):
                        self.data.qpos[jnt_adr:jnt_adr+3] = [x, y, z]
            
            # Forward dynamics
            mujoco.mj_forward(self.model, self.data)
            
            # Update viewer if active
            self.update_viewer()
            
        except Exception as e:
            self.logger.error(f"Error updating chess position: {e}")
    
    def make_chess_move(self, move_uci: str) -> bool:
        """Make a chess move and update visualization with thread safety"""
        try:
            move = chess.Move.from_uci(move_uci)
            if move in self.chess_board.legal_moves:
                self.chess_board.push(move)
                self.update_chess_position(self.chess_board.fen())
                self.logger.info(f"Chess move executed: {move_uci}")
                return True
            else:
                self.logger.warning(f"Invalid move attempted: {move_uci}")
                return False
        except Exception as e:
            self.logger.error(f"Error making chess move: {e}")
            return False
    
    def get_joint_positions(self) -> np.ndarray:
        """Return dummy joint positions for compatibility"""
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    
    def get_end_effector_position(self) -> np.ndarray:
        """Return dummy end effector position for compatibility"""
        return np.array([0.0, 0.0, 0.0])
    
    def reset_robot(self):
        """Reset the chess board to starting position"""
        try:
            self.chess_board.reset()
            self.update_chess_position(self.chess_board.fen())
            self.logger.info("Chess board reset to starting position")
        except Exception as e:
            self.logger.error(f"Error resetting board: {e}")
    
    def chess_pick_and_place(self, from_square: str, to_square: str):
        """Simulate piece movement without robot"""
        self.logger.info(f"Moving piece: {from_square} -> {to_square}")
        move_uci = from_square + to_square
        success = self.make_chess_move(move_uci)
        if success:
            time.sleep(0.5)  # Brief pause to show the move
        return success
    
    def get_board_state(self) -> Dict[str, Any]:
        """Get current board state information"""
        return {
            "fen": self.chess_board.fen(),
            "turn": self.chess_board.turn,
            "legal_moves": [move.uci() for move in self.chess_board.legal_moves],
            "is_game_over": self.chess_board.is_game_over(),
            "move_count": len(self.chess_board.move_stack),
            "viewer_active": self.viewer is not None
        }
    
    def set_camera_position(self, distance: float, elevation: float, azimuth: float):
        """Set camera position for the viewer"""
        if self.viewer is not None:
            try:
                with self.viewer_lock:
                    if self.viewer:
                        self.viewer.cam.distance = distance
                        self.viewer.cam.elevation = elevation
                        self.viewer.cam.azimuth = azimuth
                self.logger.info(f"Camera position updated: d={distance}, e={elevation}, a={azimuth}")
            except Exception as e:
                self.logger.error(f"Error setting camera position: {e}")
    
    def close(self):
        """Clean up resources"""
        self.running = False
        self.close_viewer()
        self.logger.info("Chess board environment closed")

if __name__ == "__main__":
    print("Testing Enhanced Chess Board Environment...")
    
    try:
        env = ChessBoardOnlyEnv(use_viewer=True)
        print("Chess board environment created!")
        
        # Test chess move
        print("Making chess move: e2e4")
        success = env.make_chess_move("e2e4")
        print(f"Move successful: {success}")
        time.sleep(2)
        
        print("Making another move: d7d5")
        success = env.make_chess_move("d7d5")
        print(f"Move successful: {success}")
        
        # Test board state
        state = env.get_board_state()
        print(f"Current board state: {state}")
        
        print("Demo completed! Press Enter to close...")
        input()
        env.close()
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()