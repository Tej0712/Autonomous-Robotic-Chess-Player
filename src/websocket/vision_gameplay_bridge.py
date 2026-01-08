#!/usr/bin/env python3
"""
Vision-Gameplay WebSocket Bridge
Connects the vision pipeline (run.py) and gameplay system (gameplay.py) 
with the web interface through WebSocket communication.

This bridge handles:
- Real-time vision data streaming
- Game state synchronization
- Manual move execution
- Frame processing triggers
"""

import asyncio
import websockets
import json
import logging
import time
import threading
import subprocess
import re
from typing import Dict, Any, Optional, Set
from pathlib import Path
import sys
import os
import chess

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from chess_engine.stockfish_wrapper import StockfishWrapper
from vision_data_bridge import vision_bridge

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def find_catkin_ws_path(workspace_root: Path) -> Optional[Path]:
    """
    Find catkin_ws path - can be inside workspace_root or as a sibling.
    
    Lab device structure: /home/coms4020/sd07_joseph_hoane_1 and /home/coms4020/catkin_ws are siblings.
    """
    searched_paths = []
    
    # First try: catkin_ws as sibling (lab device structure: /home/coms4020/catkin_ws)
    catkin_ws = workspace_root.parent / "catkin_ws"
    searched_paths.append(str(catkin_ws))
    if catkin_ws.exists() and catkin_ws.is_dir():
        logger.info(f"Found catkin_ws as sibling: {catkin_ws}")
        return catkin_ws
    
    # Second try: catkin_ws inside workspace_root (local development structure)
    catkin_ws = workspace_root / "catkin_ws"
    searched_paths.append(str(catkin_ws))
    if catkin_ws.exists() and catkin_ws.is_dir():
        logger.info(f"Found catkin_ws inside workspace: {catkin_ws}")
        return catkin_ws
    
    # Third try: check home directory (fallback)
    home_catkin = Path.home() / "catkin_ws"
    searched_paths.append(str(home_catkin))
    if home_catkin.exists() and home_catkin.is_dir():
        logger.info(f"Found catkin_ws in home directory: {home_catkin}")
        return home_catkin
    
    # Fourth try: check ROS_PACKAGE_PATH
    if "ROS_PACKAGE_PATH" in os.environ:
        for ros_path in os.environ["ROS_PACKAGE_PATH"].split(":"):
            ros_path_obj = Path(ros_path)
            if ros_path_obj.exists():
                candidate = ros_path_obj.parent.parent
                if candidate.name == "catkin_ws" and candidate.is_dir():
                    searched_paths.append(str(candidate))
                    logger.info(f"Found catkin_ws via ROS_PACKAGE_PATH: {candidate}")
                    return candidate
    
    logger.warning(f"Could not find catkin_ws. Workspace root: {workspace_root}")
    logger.warning(f"Searched paths: {', '.join(searched_paths)}")
    return None


def get_ros_env():
    """Get ROS environment variables for subprocess calls."""
    env = os.environ.copy()
    
    # Ensure ROS_MASTER_URI is set
    if 'ROS_MASTER_URI' not in env:
        env['ROS_MASTER_URI'] = 'http://localhost:11311'
    
    # Try to source ROS setup if available
    ros_distro = os.environ.get('ROS_DISTRO', 'noetic')
    ros_setup = f'/opt/ros/{ros_distro}/setup.bash'
    
    # If catkin_ws exists, try to source its setup.bash
    workspace_root = Path(__file__).parent.parent.parent
    catkin_ws = find_catkin_ws_path(workspace_root)
    if catkin_ws:
        catkin_setup = catkin_ws / "devel" / "setup.bash"
        if catkin_setup.exists():
            # Note: We can't actually source bash files in Python subprocess
            # But we can set PATH and other variables manually
            devel_lib = catkin_setup.parent / "lib"
            if devel_lib.exists():
                python_path = os.environ.get('PYTHONPATH', '')
                if str(devel_lib) not in python_path:
                    env['PYTHONPATH'] = f"{devel_lib}:{python_path}" if python_path else str(devel_lib)
    
    return env


class VisionGameplayBridge:
    """
    WebSocket bridge that connects vision pipeline, gameplay system, and web interface.
    Handles real-time communication between all components.
    """
    
    def __init__(self, host: str = "localhost", port: int = 8765):
        self.host = host
        self.port = port
        self.clients: Set[websockets.WebSocketServerProtocol] = set()
        
        # Game state
        self.game_active = False
        self.current_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        self.user_color = 'white'
        self.engine_color = 'black'
        
        # Vision data
        self.latest_vision_data = None
        self.latest_frame_data = None
        self.detected_pieces = []
        self.board_corners = None
        
        logger.info("Initializing Stockfish engine...")
        
        try:
            self.stockfish = StockfishWrapper(skill_level=10)
            logger.info(f"Stockfish path found: {self.stockfish.stockfish_path}")
        except FileNotFoundError as e:
            logger.error(f"Stockfish not found: {e}")
            raise RuntimeError(f"Stockfish engine not found. Please install Stockfish:\n  sudo apt-get install stockfish")
        
        if not self.stockfish.start_engine():
            logger.error("Failed to start Stockfish engine! Attempting fallback to system Stockfish...")
            
            import platform
            system = platform.system()
            if system == "Linux":
                system_paths = ["stockfish", "/usr/bin/stockfish", "/usr/games/stockfish", "/usr/local/bin/stockfish"]
                for path in system_paths:
                    try:
                        logger.info(f"Trying system Stockfish at: {path}")
                        test_result = subprocess.run(
                            [path, "--help"],
                            capture_output=True,
                            timeout=5
                        )
                        if test_result.returncode == 0:
                            logger.info(f"Found working system Stockfish at: {path}")
                            self.stockfish = StockfishWrapper(skill_level=10, stockfish_path=path)
                            if self.stockfish.start_engine():
                                logger.info("Successfully started system Stockfish!")
                                return
                    except Exception as e:
                        logger.debug(f"System Stockfish test failed for {path}: {e}")
                        continue
            
            logger.error("Failed to start Stockfish engine with all fallback methods!")
            logger.error("Please install Stockfish: sudo apt-get install stockfish")
            raise RuntimeError("Failed to start Stockfish engine. Please install system Stockfish: sudo apt-get install stockfish")
        
        logger.info("Stockfish engine started successfully")
        
        # Chess board for proper move validation and FEN updates
        self.chess_board = chess.Board()
        
        # Thread safety
        self.clients_lock = threading.Lock()
        
        # Game tracking
        self.move_history = []
        self.last_move_time = 0
        
        # Robot control
        self.robot_enabled = False
        self.robot_sequence_running = False
        
    async def register_client(self, websocket):
        """Register a new web client."""
        with self.clients_lock:
            self.clients.add(websocket)
        
        client_count = len(self.clients)
        logger.info(f"Web client connected. Total clients: {client_count}")
        
        # Send initial state
        await self.send_to_client(websocket, {
            "type": "initial_state",
            "data": {
                "game_active": self.game_active,
                "current_fen": self.current_fen,
                "user_color": self.user_color,
                "engine_color": self.engine_color,
                "detected_pieces": self.detected_pieces,
                "board_corners": self.board_corners
            }
        })
    
    async def unregister_client(self, websocket):
        """Remove web client."""
        with self.clients_lock:
            self.clients.discard(websocket)
        
        client_count = len(self.clients)
        logger.info(f"Web client disconnected. Total clients: {client_count}")
    
    async def handle_message(self, websocket, message_str: str):
        """Handle incoming WebSocket messages from web interface."""
        try:
            message = json.loads(message_str)
            msg_type = message.get("type")
            data = message.get("data", {})
            
            logger.debug(f"Received message: {msg_type}")
            
            # Route messages to appropriate handlers
            handlers = {
                "start_game": self.handle_start_game,
                "manual_move": self.handle_manual_move,
                "check_frame": self.handle_check_frame,
                "get_engine_suggestion": self.handle_get_engine_suggestion,
                "get_game_state": self.handle_get_game_state,
                "get_vision_data": self.handle_get_vision_data,
                "reset_game": self.handle_reset_game,
                "execute_pick_sequence": self.handle_execute_pick_sequence,
                "enable_robot": self.handle_enable_robot,
                "get_waypoints": self.handle_get_waypoints,
                "save_current_waypoint": self.handle_save_current_waypoint,
                "move_to_waypoint": self.handle_move_to_waypoint,
                "test_sequence": self.handle_test_sequence,
                "detect_and_move": self.handle_detect_and_move,
                "get_current_position": self.handle_get_current_position
            }
            
            handler = handlers.get(msg_type)
            if handler:
                if msg_type == "get_waypoints":
                    await handler(data, websocket)
                else:
                    await handler(data)
            else:
                await self.send_error(websocket, f"Unknown message type: {msg_type}")
                
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error: {e}")
            await self.send_error(websocket, "Invalid JSON format")
        except Exception as e:
            logger.error(f"Message handling error: {e}")
            await self.send_error(websocket, f"Server error: {str(e)}")
    
    async def handle_start_game(self, data: Dict[str, Any]):
        """Start a new chess game."""
        try:
            user_color = data.get("user_color", "white")
            self.user_color = user_color
            self.engine_color = "black" if user_color == "white" else "white"
            
            # Initialize game
            self.game_active = True
            self.chess_board.reset()
            self.current_fen = self.chess_board.fen()
            self.move_history = []
            self.last_move_time = 0
            
            logger.info(f"Game started! User plays as {user_color}")
            
            await self.broadcast_to_all({
                "type": "game_started",
                "data": {
                    "user_color": self.user_color,
                    "engine_color": self.engine_color,
                    "current_fen": self.current_fen,
                    "message": f"Game started! You are playing as {user_color}"
                }
            })
            
            # Get initial engine move if it's engine's turn
            is_white_turn = self.chess_board.turn
            is_engine_white = (self.engine_color == "white")
            
            if is_white_turn == is_engine_white:
                await self.get_and_broadcast_engine_move()
                
        except Exception as e:
            logger.error(f"Start game error: {e}")
            await self.broadcast_error(f"Failed to start game: {e}")
    
    async def handle_manual_move(self, data: Dict[str, Any]):
        """Handle manual move from web interface."""
        try:
            move_uci = data.get("move")
            if not move_uci:
                await self.broadcast_error("No move provided")
                return
            
            if not self.game_active:
                await self.broadcast_error("No active game")
                return
            
            logger.info(f"Processing manual move: {move_uci}")
            
            # Validate and check move type BEFORE executing
            try:
                move = chess.Move.from_uci(move_uci)
                if move not in self.chess_board.legal_moves:
                    await self.broadcast_error(f"Invalid move: {move_uci}")
                    return
                
                # Detect move type BEFORE executing (need to check board state before move)
                is_capture = self.chess_board.is_capture(move)
                is_castling = self.chess_board.is_castling(move)
                is_en_passant = self.chess_board.is_en_passant(move)
                is_promotion = move.promotion is not None
                
                # Get captured piece info if it's a capture (before executing move)
                captured_piece_color = None
                if is_capture:
                    captured_piece = self.chess_board.piece_at(move.to_square)
                    if captured_piece:
                        captured_piece_color = "white" if captured_piece.color == chess.WHITE else "black"
                
                # Determine castling info if it's castling
                castling_color = None
                is_long_castle = None
                if is_castling:
                    source_square = move_uci[:2]
                    castling_color = "white" if source_square[1] == "1" else "black"
                    is_long_castle = ord(move_uci[2]) < ord(move_uci[0])
                
                # Store move info for robot execution
                move_info = {
                    "is_capture": is_capture,
                    "is_castling": is_castling,
                    "is_en_passant": is_en_passant,
                    "is_promotion": is_promotion,
                    "captured_piece_color": captured_piece_color,
                    "promotion": move.promotion,
                    "castling_color": castling_color,
                    "is_long_castle": is_long_castle
                }
                
                # Execute move on board
                self.chess_board.push(move)
                self.current_fen = self.chess_board.fen()
                self.move_history.append(move_uci)
                self.last_move_time = time.time()
                
                logger.info(f"Manual move {move_uci} executed successfully")
                if is_capture:
                    logger.info(f"Move is a capture (captured {captured_piece_color} piece)")
                if is_castling:
                    logger.info(f"Move is castling")
                if is_en_passant:
                    logger.info(f"Move is en passant")
                if is_promotion:
                    logger.info(f"Move is promotion to {chess.piece_symbol(move.promotion)}")
                    
            except Exception as e:
                await self.broadcast_error(f"Invalid move format: {move_uci}")
                return
            
            await self.broadcast_to_all({
                "type": "move_executed",
                "data": {
                    "move": move_uci,
                    "fen": self.current_fen,
                    "message": f"Move {move_uci} executed",
                    "move_history": self.move_history
                }
            })
            
            # Execute robot movement if enabled
            if self.robot_enabled and not self.robot_sequence_running:
                source_square = move_uci[:2]
                target_square = move_uci[2:4]
                
                logger.info(f"Robot enabled - executing move sequence: {source_square} -> {target_square} (capture={move_info['is_capture']}, castling={move_info['is_castling']})")
                # Wait for human's robot sequence to complete before getting Stockfish move
                await self.execute_robot_move_sequence(source_square, target_square, move_info)
                logger.info("Human's robot sequence completed, now getting Stockfish move...")
            elif not self.robot_enabled:
                logger.debug("Robot movement disabled - skipping robot sequence")
            elif self.robot_sequence_running:
                logger.warning("Robot sequence already running - skipping new sequence")
            
            # Get engine response if it's engine's turn
            # (Only after human's robot sequence completes if robot is enabled)
            is_white_turn = self.chess_board.turn
            is_engine_white = (self.engine_color == "white")
            
            logger.info(f"After user move {move_uci}: is_white_turn={is_white_turn}, is_engine_white={is_engine_white}")
            
            if is_white_turn == is_engine_white:
                logger.info("It's the engine's turn, getting Stockfish move...")
                await self.get_and_broadcast_engine_move()
            else:
                logger.info("It's the user's turn, waiting for next move")
                
        except Exception as e:
            logger.error(f"Manual move error: {e}")
            await self.broadcast_error(f"Move failed: {e}")
    
    async def handle_check_frame(self, data: Dict[str, Any]):
        """Check for new frame data from vision pipeline."""
        try:
            logger.info("Checking for new frame data...")
            
            # Check for latest frame data from run.py
            frame_data = self.get_latest_frame_data()
            
            if frame_data:
                logger.info("New frame data found, processing...")
                
                # Simple frame processing - just acknowledge the frame
                await self.broadcast_to_all({
                    "type": "frame_processed",
                    "data": {
                        "message": "Frame processed successfully",
                        "confidence": 0.85,
                        "method_used": "vision_pipeline"
                    }
                })
            else:
                await self.broadcast_to_all({
                    "type": "no_new_frame",
                    "data": {
                        "message": "No new frame data available"
                    }
                })
                
        except Exception as e:
            logger.error(f"Check frame error: {e}")
            await self.broadcast_error(f"Frame check failed: {e}")
    
    async def handle_get_engine_suggestion(self, data: Dict[str, Any]):
        """Get engine move suggestion."""
        try:
            if not self.game_active:
                await self.broadcast_error("No active game")
                return
            
            # Check if it's the engine's turn
            is_white_turn = self.chess_board.turn
            is_engine_white = (self.engine_color == "white")
            
            if is_white_turn == is_engine_white:
                # It's the engine's turn, make the move
                await self.get_and_broadcast_engine_move()
            else:
                # It's the human's turn, just get a suggestion
                engine_move = self.stockfish.get_best_move(self.current_fen, time_limit=2.0)
                if engine_move:
                    await self.broadcast_to_all({
                        "type": "engine_suggestion",
                        "data": {
                            "suggestion": engine_move,
                            "message": f"Engine suggests: {engine_move}"
                        }
                    })
                else:
                    await self.broadcast_to_all({
                        "type": "engine_thinking",
                        "data": {
                            "message": "Engine is thinking..."
                        }
                    })
            
        except Exception as e:
            logger.error(f"Engine suggestion error: {e}")
            await self.broadcast_error(f"Engine suggestion failed: {e}")
    
    async def handle_get_game_state(self, data: Dict[str, Any]):
        """Get current game state."""
        try:
            # Get latest vision data
            camera_feed = vision_bridge.get_camera_feed_base64()
            detected_pieces = vision_bridge.get_detected_pieces()
            board_corners = vision_bridge.get_board_corners()
            
            await self.broadcast_to_all({
                "type": "game_state_update",
                "data": {
                    "game_active": self.game_active,
                    "current_fen": self.current_fen,
                    "user_color": self.user_color,
                    "engine_color": self.engine_color,
                    "move_history": self.move_history,
                    "detected_pieces": detected_pieces,
                    "board_corners": board_corners,
                    "camera_feed": camera_feed
                }
            })
            
        except Exception as e:
            logger.error(f"Get game state error: {e}")
            await self.broadcast_error(f"Failed to get game state: {e}")
    
    async def handle_get_vision_data(self, data: Dict[str, Any]):
        """Get current vision data."""
        try:
            # Get latest vision data
            camera_feed = vision_bridge.get_camera_feed_base64()
            detected_pieces = vision_bridge.get_detected_pieces()
            board_corners = vision_bridge.get_board_corners()
            
            await self.broadcast_to_all({
                "type": "vision_data_update",
                "data": {
                    "camera_feed": camera_feed,
                    "detected_pieces": detected_pieces,
                    "board_corners": board_corners
                }
            })
            
        except Exception as e:
            logger.error(f"Get vision data error: {e}")
            await self.broadcast_error(f"Failed to get vision data: {e}")
    
    async def handle_reset_game(self, data: Dict[str, Any]):
        """Reset the current game."""
        try:
            self.game_active = False
            self.chess_board.reset()
            self.current_fen = self.chess_board.fen()
            self.move_history = []
            self.last_move_time = 0
            self.detected_pieces = []
            self.board_corners = None
            
            logger.info("Game reset")
            
            await self.broadcast_to_all({
                "type": "game_reset",
                "data": {
                    "message": "Game reset to starting position"
                }
            })
            
        except Exception as e:
            logger.error(f"Reset game error: {e}")
            await self.broadcast_error(f"Failed to reset game: {e}")
    
    def get_latest_frame_data(self) -> Optional[Dict[str, Any]]:
        """Get the latest frame data from vision pipeline."""
        try:
            return vision_bridge.get_latest_frame_data()
        except Exception as e:
            logger.error(f"Error getting latest frame data: {e}")
            return None
    
    async def get_and_broadcast_engine_move(self):
        """Get engine move and broadcast it."""
        try:
            if not self.game_active:
                logger.debug("Game not active, skipping engine move")
                return
            
            if self.stockfish is None:
                logger.error("Stockfish engine is not initialized")
                await self.broadcast_error("Chess engine not available")
                return
            
            if self.stockfish.engine is None:
                logger.warning("Stockfish engine is None, attempting to restart...")
                if not self.stockfish.start_engine():
                    logger.error("Failed to restart Stockfish engine")
                    await self.broadcast_error("Failed to start chess engine")
                    return
            
            logger.info(f"Getting Stockfish move for FEN: {self.current_fen[:50]}...")
            engine_move = self.stockfish.get_best_move(self.current_fen, time_limit=2.0)
            
            if engine_move:
                logger.info(f"Engine suggests: {engine_move}")
                
                # Execute the engine move using chess library
                try:
                    move = chess.Move.from_uci(engine_move)
                    if move not in self.chess_board.legal_moves:
                        logger.error(f"Engine move {engine_move} is not legal")
                        return
                    
                    # Detect move type BEFORE executing
                    is_capture = self.chess_board.is_capture(move)
                    is_castling = self.chess_board.is_castling(move)
                    is_en_passant = self.chess_board.is_en_passant(move)
                    is_promotion = move.promotion is not None
                    
                    captured_piece_color = None
                    if is_capture:
                        captured_piece = self.chess_board.piece_at(move.to_square)
                        if captured_piece:
                            captured_piece_color = "white" if captured_piece.color == chess.WHITE else "black"
                    
                    # Determine castling info if it's castling
                    castling_color = None
                    is_long_castle = None
                    if is_castling:
                        source_square = engine_move[:2]
                        castling_color = "white" if source_square[1] == "1" else "black"
                        is_long_castle = ord(engine_move[2]) < ord(engine_move[0])
                    
                    move_info = {
                        "is_capture": is_capture,
                        "is_castling": is_castling,
                        "is_en_passant": is_en_passant,
                        "is_promotion": is_promotion,
                        "captured_piece_color": captured_piece_color,
                        "promotion": move.promotion,
                        "castling_color": castling_color,
                        "is_long_castle": is_long_castle
                    }
                    
                    # Execute move on board
                    self.chess_board.push(move)
                    self.current_fen = self.chess_board.fen()
                    self.move_history.append(engine_move)
                    self.last_move_time = time.time()
                    
                    if is_capture:
                        logger.info(f"Engine move is a capture (captured {captured_piece_color} piece)")
                    if is_castling:
                        logger.info(f"Engine move is castling")
                    if is_en_passant:
                        logger.info(f"Engine move is en passant")
                    if is_promotion:
                        logger.info(f"Engine move is promotion")
                    
                    # Execute robot movement if enabled
                    if self.robot_enabled and not self.robot_sequence_running:
                        source_square = engine_move[:2]
                        target_square = engine_move[2:4]
                        logger.info(f"Robot enabled - executing engine move sequence: {source_square} -> {target_square}")
                        asyncio.create_task(self.execute_robot_move_sequence(source_square, target_square, move_info))
                    
                except Exception as e:
                    logger.error(f"Invalid engine move format: {engine_move}")
                    return
                
                await self.broadcast_to_all({
                    "type": "engine_move",
                    "data": {
                        "move": engine_move,
                        "fen": self.current_fen,
                        "message": f"Engine played: {engine_move}",
                        "move_history": self.move_history
                    }
                })
            else:
                logger.warning("Stockfish returned no move")
                await self.broadcast_to_all({
                    "type": "engine_error",
                    "data": {
                        "message": "Engine could not find a move. Check logs for details."
                    }
                })
                
        except Exception as e:
            logger.error(f"Engine move error: {e}", exc_info=True)
            await self.broadcast_error(f"Engine move failed: {e}")
    
    async def send_to_client(self, websocket, message: Dict[str, Any]):
        """Send message to specific client."""
        try:
            if websocket.close_code is not None:
                await self.unregister_client(websocket)
                return
                
            await websocket.send(json.dumps(message))
            
        except websockets.exceptions.ConnectionClosed:
            await self.unregister_client(websocket)
        except Exception as e:
            logger.error(f"Failed to send message to client: {e}")
            await self.unregister_client(websocket)
    
    async def send_error(self, websocket, error_msg: str):
        """Send error message to client."""
        await self.send_to_client(websocket, {
            "type": "error",
            "data": {"message": error_msg}
        })
    
    async def broadcast_to_all(self, message: Dict[str, Any]):
        """Broadcast message to all connected clients."""
        if not self.clients:
            return
            
        clients_copy = self.clients.copy()
        
        # Use gather to send to all clients concurrently
        tasks = [self.send_to_client(client, message) for client in clients_copy]
        
        try:
            await asyncio.gather(*tasks, return_exceptions=True)
        except Exception as e:
            logger.error(f"Broadcast error: {e}")
    
    async def broadcast_error(self, error_msg: str):
        """Broadcast error to all clients."""
        await self.broadcast_to_all({
            "type": "error",
            "data": {"message": error_msg}
        })
    
    async def client_handler(self, websocket, path: str = None):
        """Handle individual WebSocket client connections."""
        client_addr = websocket.remote_address
        logger.info(f"New connection from {client_addr}")
        
        try:
            # Register client
            await self.register_client(websocket)
            
            # Handle messages
            async for message in websocket:
                await self.handle_message(websocket, message)
                
        except websockets.exceptions.ConnectionClosed:
            logger.info(f"Client {client_addr} disconnected normally")
        except Exception as e:
            logger.error(f"Client handler error for {client_addr}: {e}")
        finally:
            # Always clean up
            await self.unregister_client(websocket)
    
    async def vision_update_loop(self):
        """Continuously poll vision data bridge and push updates to clients."""
        logger.info("Starting vision update loop...")
        last_camera_feed = None
        last_pieces_count = 0
        
        while True:
            try:
                # Check if we have any connected clients
                if not self.clients:
                    await asyncio.sleep(0.5)
                    continue
                
                # Get latest vision data from the bridge
                camera_feed = vision_bridge.get_camera_feed_base64()
                detected_pieces = vision_bridge.get_detected_pieces()
                board_corners = vision_bridge.get_board_corners()
                
                # Only broadcast if data has changed
                pieces_count = len(detected_pieces) if detected_pieces else 0
                data_changed = (
                    camera_feed != last_camera_feed or 
                    pieces_count != last_pieces_count
                )
                
                if data_changed and camera_feed:
                    # Update cached values
                    last_camera_feed = camera_feed
                    last_pieces_count = pieces_count
                    
                    # Broadcast to all clients
                    await self.broadcast_to_all({
                        "type": "vision_data_update",
                        "data": {
                            "camera_feed": camera_feed,
                            "detected_pieces": detected_pieces or [],
                            "board_corners": board_corners or [],
                            "timestamp": time.time()
                        }
                    })
                    
                    logger.debug(f"Broadcasted vision update: {pieces_count} pieces detected")
                
                # Poll every 500ms to reduce flickering
                await asyncio.sleep(0.5)
                
            except Exception as e:
                logger.error(f"Vision update loop error: {e}")
                await asyncio.sleep(1)  # Back off on error
    
    async def start_server(self):
        """Start the WebSocket server."""
        logger.info(f"Starting Vision-Gameplay Bridge on {self.host}:{self.port}")
        
        # Initialize server
        server = await websockets.serve(
            self.client_handler, 
            self.host, 
            self.port,
            ping_interval=20,
            ping_timeout=10,
            close_timeout=10
        )
        
        logger.info("Vision-Gameplay Bridge started successfully!")
        logger.info(f"WebSocket server listening on ws://{self.host}:{self.port}")
        logger.info("Ready to connect vision pipeline and gameplay system!")
        
        # Start the vision update loop as a background task
        vision_task = asyncio.create_task(self.vision_update_loop())
        
        # Keep server running
        try:
            await server.wait_closed()
        except KeyboardInterrupt:
            logger.info("Server shutdown requested")
        finally:
            vision_task.cancel()
            await self.cleanup()
    
    async def handle_enable_robot(self, data: Dict[str, Any]):
        """Enable/disable automatic robot movement on chess moves."""
        self.robot_enabled = data.get("enabled", False)
        await self.broadcast_to_all({
            "type": "robot_enabled",
            "data": {"enabled": self.robot_enabled}
        })
        logger.info(f"Robot movement {'enabled' if self.robot_enabled else 'disabled'}")
    
    async def handle_get_waypoints(self, data: Dict[str, Any], websocket=None):
        """Get all saved waypoints from both robot_waypoints.json and chess_square_waypoints.json."""
        try:
            workspace_root = Path(__file__).parent.parent.parent
            waypoint_file = workspace_root / "config" / "robot_waypoints.json"
            chess_square_file = workspace_root / "config" / "chess_square_waypoints.json"
            
            logger.info(f"Loading waypoints from: {waypoint_file} and {chess_square_file}")
            
            waypoints = {}
            
            # Load robot waypoints (home, board_hover, etc.)
            if waypoint_file.exists():
                import json
                with open(waypoint_file, 'r') as f:
                    robot_waypoints = json.load(f)
                    waypoints.update(robot_waypoints)
                    logger.info(f"Loaded {len(robot_waypoints)} robot waypoints")
            else:
                logger.warning(f"Robot waypoints file not found: {waypoint_file}")
            
            # Load chess square waypoints (a1, a2, etc. with drop and hover)
            if chess_square_file.exists():
                import json
                with open(chess_square_file, 'r') as f:
                    chess_waypoints = json.load(f)
                    # Flatten chess square waypoints: "a1_drop", "a1_hover", etc.
                    for square, positions in chess_waypoints.items():
                        if "drop" in positions:
                            waypoints[f"{square}_drop"] = positions["drop"]
                        if "hover" in positions:
                            waypoints[f"{square}_hover"] = positions["hover"]
                    logger.info(f"Loaded {len(chess_waypoints)} chess squares, total waypoints: {len(waypoints)}")
            else:
                logger.warning(f"Chess square waypoints file not found: {chess_square_file}")
            
            response = {
                "type": "waypoints_update",
                "data": {"waypoints": waypoints}
            }
            
            if websocket:
                await self.send_to_client(websocket, response)
            else:
                await self.broadcast_to_all(response)
                
            logger.info(f"Sent {len(waypoints)} waypoints to client(s)")
        except Exception as e:
            logger.error(f"Error getting waypoints: {e}", exc_info=True)
            error_msg = f"Failed to get waypoints: {e}"
            if websocket:
                await self.send_error(websocket, error_msg)
            else:
                await self.broadcast_error(error_msg)
    
    async def handle_save_current_waypoint(self, data: Dict[str, Any]):
        """Save current robot position as a waypoint."""
        try:
            name = data.get("name")
            if not name:
                await self.broadcast_error("No waypoint name provided")
                return
            
            cmd = ["rosrun", "chess_ros_bridge", "move_robot_manual.py", "--current"]
            
            def get_current_position():
                try:
                    env = get_ros_env()
                    workspace_root = Path(__file__).parent.parent.parent
                    catkin_ws = find_catkin_ws_path(workspace_root)
                    
                    if catkin_ws:
                        bash_cmd = f"source /opt/ros/noetic/setup.bash && source {catkin_ws}/devel/setup.bash && {' '.join(cmd)}"
                    else:
                        bash_cmd = f"source /opt/ros/noetic/setup.bash && {' '.join(cmd)}"
                    
                    process = subprocess.run(
                        bash_cmd,
                        shell=True,
                        capture_output=True,
                        text=True,
                        timeout=5.0,
                        cwd=str(workspace_root),
                        env=env,
                        executable='/bin/bash'
                    )
                    if process.returncode == 0:
                        output = process.stdout
                        for line in output.split('\n'):
                            if 'Current joint positions:' in line:
                                match = re.search(r'\[([\d\.,\-\s]+)\]', line)
                                if match:
                                    joints_str = match.group(1)
                                    joints = [float(x.strip()) for x in joints_str.split(',')]
                                    return joints
                    return None
                except Exception as e:
                    logger.error(f"Error getting current position: {e}")
                    return None
            
            loop = asyncio.get_event_loop()
            joints = await loop.run_in_executor(None, get_current_position)
            
            if joints and len(joints) == 6:
                workspace_root = Path(__file__).parent.parent.parent
                waypoint_file = workspace_root / "config" / "robot_waypoints.json"
                
                import json
                waypoints = {}
                if waypoint_file.exists():
                    with open(waypoint_file, 'r') as f:
                        waypoints = json.load(f)
                
                waypoints[name] = joints
                
                waypoint_file.parent.mkdir(parents=True, exist_ok=True)
                with open(waypoint_file, 'w') as f:
                    json.dump(waypoints, f, indent=2)
                
                await self.broadcast_to_all({
                    "type": "waypoints_update",
                    "data": {"waypoints": waypoints}
                })
                logger.info(f"Saved waypoint '{name}'")
            else:
                await self.broadcast_error("Failed to get current robot position")
        except Exception as e:
            logger.error(f"Error saving waypoint: {e}")
            await self.broadcast_error(f"Failed to save waypoint: {e}")
    
    async def handle_move_to_waypoint(self, data: Dict[str, Any]):
        """Move robot to a specific waypoint."""
        try:
            waypoint_name = data.get("waypoint")
            if not waypoint_name:
                await self.broadcast_error("No waypoint name provided")
                return
            
            workspace_root = Path(__file__).parent.parent.parent
            waypoint_file = workspace_root / "config" / "robot_waypoints.json"
            chess_square_file = workspace_root / "config" / "chess_square_waypoints.json"
            
            joints = None
            
            # First check robot_waypoints.json
            if waypoint_file.exists():
                import json
                with open(waypoint_file, 'r') as f:
                    waypoints = json.load(f)
                    if waypoint_name in waypoints:
                        joints = waypoints[waypoint_name]
            
            # If not found, check chess_square_waypoints.json
            if joints is None and chess_square_file.exists():
                import json
                with open(chess_square_file, 'r') as f:
                    chess_waypoints = json.load(f)
                    # Check if it's a square_hover or square_drop format
                    if "_" in waypoint_name:
                        square, pos_type = waypoint_name.rsplit("_", 1)
                        if square in chess_waypoints and pos_type in chess_waypoints[square]:
                            joints = chess_waypoints[square][pos_type]
                    # Or check if it's just a square name (default to hover)
                    elif waypoint_name in chess_waypoints:
                        if "hover" in chess_waypoints[waypoint_name]:
                            joints = chess_waypoints[waypoint_name]["hover"]
            
            if joints is None:
                await self.broadcast_error(f"Waypoint '{waypoint_name}' not found")
                return
            
            if len(joints) != 6:
                await self.broadcast_error("Invalid waypoint data")
                return
            
            cmd = [
                "rosrun", "chess_ros_bridge", "move_robot_manual.py"
            ] + [str(j) for j in joints]
            
            catkin_ws = find_catkin_ws_path(workspace_root)
            
            def move_robot():
                try:
                    env = get_ros_env()
                    
                    if catkin_ws:
                        bash_cmd = f"source /opt/ros/noetic/setup.bash && source {catkin_ws}/devel/setup.bash && {' '.join(cmd)}"
                    else:
                        bash_cmd = f"source /opt/ros/noetic/setup.bash && {' '.join(cmd)}"
                    
                    logger.debug(f"Executing waypoint movement with bash: {bash_cmd}")
                    
                    process = subprocess.run(
                        bash_cmd,
                        shell=True,
                        capture_output=True,
                        text=True,
                        timeout=30.0,
                        cwd=str(workspace_root),
                        env=env,
                        executable='/bin/bash'
                    )
                    
                    if process.stdout:
                        logger.info(f"Waypoint movement stdout: {process.stdout}")
                    if process.stderr:
                        logger.warning(f"Waypoint movement stderr: {process.stderr}")
                    
                    return process.returncode == 0
                except Exception as e:
                    logger.error(f"Error moving robot: {e}")
                    return False
            
            loop = asyncio.get_event_loop()
            success = await loop.run_in_executor(None, move_robot)
            
            if success:
                await self.broadcast_to_all({
                    "type": "robot_movement_complete",
                    "data": {"waypoint": waypoint_name}
                })
            else:
                await self.broadcast_to_all({
                    "type": "robot_movement_failed",
                    "data": {"error": "Robot movement failed", "waypoint": waypoint_name}
                })
        except Exception as e:
            logger.error(f"Error moving to waypoint: {e}")
            await self.broadcast_error(f"Failed to move to waypoint: {e}")
    
    async def handle_test_sequence(self, data: Dict[str, Any]):
        """Test robot sequence (home -> board_hover -> home)."""
        try:
            # Use waypoint movement for home and board_hover
            await self.handle_move_to_waypoint({"waypoint": "home"})
            await asyncio.sleep(2.0)
            await self.handle_move_to_waypoint({"waypoint": "board_hover"})
            await asyncio.sleep(2.0)
            await self.handle_move_to_waypoint({"waypoint": "home"})
        except Exception as e:
            logger.error(f"Error testing sequence: {e}")
            await self.broadcast_error(f"Test sequence failed: {e}")
    
    async def handle_detect_and_move(self, data: Dict[str, Any]):
        """Detect pawn and execute move sequence."""
        try:
            workspace_root = Path(__file__).parent.parent.parent
            frame_data_file = workspace_root / "gameplay_data" / "latest_frame_data.json"
            
            if not frame_data_file.exists():
                await self.broadcast_error("No vision data available")
                return
            
            import json
            with open(frame_data_file, 'r') as f:
                frame_data = json.load(f)
            
            vision_results = frame_data.get('vision_results', {})
            detected_pieces = vision_results.get('detected_pieces', [])
            
            # Handle both tuple format (label, bbox, conf) and dict format
            pawns = []
            for p in detected_pieces:
                if isinstance(p, (list, tuple)) and len(p) >= 1:
                    label = p[0] if isinstance(p[0], str) else str(p[0])
                elif isinstance(p, dict):
                    label = p.get('label', '')
                else:
                    continue
                if 'pawn' in label.lower():
                    pawns.append(p)
            
            if not pawns:
                await self.broadcast_error("No pawns detected in current frame")
                return
            
            # Try to get square from piece_map if available
            source_square = None
            piece_map = vision_results.get('piece_map', {})
            if piece_map:
                # Find first square with a pawn (P or p in FEN notation)
                for square, piece in piece_map.items():
                    if piece.lower() == 'p':
                        source_square = square
                        break
            
            # If no square found from piece_map, cannot determine square from bbox alone
            # Square detection requires homography transformation which is not available here
            if not source_square:
                await self.broadcast_error("Could not determine pawn square. piece_map not available in vision data. Ensure vision pipeline generates piece_map with square coordinates.")
                return
            
            logger.info(f"Moving to detected pawn at square: {source_square}")
            await self.execute_robot_move_sequence(source_square, None)
        except Exception as e:
            logger.error(f"Error in detect and move: {e}")
            await self.broadcast_error(f"Detect and move failed: {e}")
    
    async def handle_get_current_position(self, data: Dict[str, Any]):
        """Get current robot joint positions using rostopic echo."""
        try:
            cmd = ["rostopic", "echo", "-n", "1", "/joint_states"]
            
            def get_current_position():
                try:
                    env = get_ros_env()
                    workspace_root = Path(__file__).parent.parent.parent
                    catkin_ws = find_catkin_ws_path(workspace_root)
                    
                    logger.info(f"Getting current position - workspace: {workspace_root}, catkin_ws: {catkin_ws}")
                    
                    if catkin_ws:
                        bash_cmd = f"source /opt/ros/noetic/setup.bash && source {catkin_ws}/devel/setup.bash && {' '.join(cmd)}"
                    else:
                        bash_cmd = f"source /opt/ros/noetic/setup.bash && {' '.join(cmd)}"
                    
                    logger.debug(f"Executing: {bash_cmd}")
                    
                    process = subprocess.run(
                        bash_cmd,
                        shell=True,
                        capture_output=True,
                        text=True,
                        timeout=5.0,
                        cwd=str(workspace_root),
                        env=env,
                        executable='/bin/bash'
                    )
                    
                    if process.stdout:
                        logger.debug(f"rostopic stdout: {process.stdout[:200]}")
                    if process.stderr:
                        logger.debug(f"rostopic stderr: {process.stderr[:200]}")
                    
                    if process.returncode == 0:
                        output = process.stdout
                        # Parse YAML-like output from rostopic echo
                        # Look for position: [x, y, z, ...]
                        position_match = re.search(r'position:\s*\[([\d\.,\-\s]+)\]', output, re.MULTILINE)
                        if position_match:
                            joints_str = position_match.group(1)
                            joints = [float(x.strip()) for x in joints_str.split(',')]
                            if len(joints) >= 6:
                                return joints[:6]
                        
                        # Fallback: try to find array format
                        array_match = re.search(r'\[([\d\.,\-\s]+)\]', output)
                        if array_match:
                            joints_str = array_match.group(1)
                            joints = [float(x.strip()) for x in joints_str.split(',')]
                            if len(joints) >= 6:
                                return joints[:6]
                    
                    logger.warning(f"Failed to parse joint positions. Return code: {process.returncode}")
                    logger.warning(f"stdout: {process.stdout}")
                    logger.warning(f"stderr: {process.stderr}")
                    return None
                except subprocess.TimeoutExpired:
                    logger.error("rostopic echo timed out after 5 seconds")
                    return None
                except FileNotFoundError as e:
                    logger.error(f"Command not found: {e}. Is ROS installed and in PATH?")
                    return None
                except Exception as e:
                    logger.error(f"Error getting current position: {e}", exc_info=True)
                    return None
            
            loop = asyncio.get_event_loop()
            joints = await loop.run_in_executor(None, get_current_position)
            
            if joints and len(joints) == 6:
                await self.broadcast_to_all({
                    "type": "current_position",
                    "data": {"joints": joints}
                })
            else:
                await self.broadcast_error("Failed to get current robot position. Make sure ROS is running and robot is connected.")
        except Exception as e:
            logger.error(f"Error getting current position: {e}")
            await self.broadcast_error(f"Failed to get current position: {e}")
    
    async def handle_execute_pick_sequence(self, data: Dict[str, Any]):
        """Manually trigger pick-and-place sequence."""
        source = data.get("source")
        target = data.get("target")
        if source:
            await self.execute_robot_move_sequence(source, target)
        else:
            await self.broadcast_error("No source square provided")
    
    async def execute_robot_move_sequence(self, source_square: str, target_square: Optional[str] = None, move_info: Optional[Dict[str, Any]] = None):
        """Execute full pick-and-place sequence for a chess move."""
        if self.robot_sequence_running:
            logger.warning("Robot sequence already running")
            return
        
        self.robot_sequence_running = True
        
        try:
            await self.broadcast_to_all({
                "type": "robot_sequence_started",
                "data": {
                    "source": source_square,
                    "target": target_square,
                    "message": f"Starting robot sequence: {source_square} -> {target_square or 'N/A'}"
                }
            })
            
            workspace_root = Path(__file__).parent.parent.parent
            logger.info(f"Workspace root (sd07 folder): {workspace_root}")
            logger.info(f"Expected sibling catkin_ws: {workspace_root.parent / 'catkin_ws'}")
            
            catkin_ws = find_catkin_ws_path(workspace_root)
            
            if not catkin_ws:
                sibling_path = workspace_root.parent / "catkin_ws"
                error_msg = (
                    f"Could not find catkin_ws directory.\n"
                    f"Workspace root (sd07 folder): {workspace_root}\n"
                    f"Expected sibling location: {sibling_path}\n"
                    f"Sibling exists: {sibling_path.exists()}\n"
                    f"Note: On lab device, catkin_ws should be a sibling of sd07_joseph_hoane_1 folder"
                )
                logger.error(error_msg)
                await self.broadcast_error(f"Could not find catkin_ws. Expected at: {sibling_path}")
                return
            
            logger.info(f"Using catkin_ws: {catkin_ws}")
            logger.info(f"catkin_ws is sibling: {catkin_ws.parent == workspace_root.parent}")
            
            script_path = catkin_ws / "src" / "chess_ros_bridge" / "scripts" / "chess_move_executor.py"
            script_path = script_path.resolve()
            
            logger.info(f"Looking for chess move executor at: {script_path}")
            logger.info(f"Script exists: {script_path.exists()}")
            
            if not script_path.exists():
                error_msg = f"Chess move executor script not found at: {script_path}"
                logger.error(error_msg)
                await self.broadcast_error(f"Chess move executor not found. Check server logs for details.")
                return
            
            if not target_square:
                logger.warning(f"No target square provided for move {source_square}, cannot execute sequence")
                await self.broadcast_error(f"Cannot execute robot sequence: target square is required")
                return
            
            cmd = [
                "rosrun", "chess_ros_bridge", "chess_move_executor.py", source_square, target_square
            ]
            
            if move_info:
                if move_info.get("is_en_passant"):
                    cmd.append("--en-passant")
                elif move_info.get("is_castling"):
                    cmd.append("--castling")
                    castling_color = move_info.get("castling_color", "white")
                    is_long = move_info.get("is_long_castle", False)
                    cmd.append(castling_color)
                    cmd.append("long" if is_long else "short")
                    logger.info(f"Castling detected: {castling_color} {'queenside' if is_long else 'kingside'}")
                else:
                    if move_info.get("is_capture"):
                        cmd.append("--capture")
                        if move_info.get("captured_piece_color"):
                            cmd.append(move_info["captured_piece_color"])
                    if move_info.get("is_promotion"):
                        cmd.append("--promotion")
                        promotion_piece = chess.piece_symbol(move_info.get("promotion", chess.QUEEN))
                        cmd.append(promotion_piece)
            
            logger.info(f"Command with move info: {' '.join(cmd)}")
            
            def run_robot_sequence():
                try:
                    logger.info(f"Executing robot sequence command: {' '.join(cmd)}")
                    logger.info(f"Working directory: {workspace_root}")
                    logger.info(f"Catkin workspace: {catkin_ws}")
                    
                    env = get_ros_env()
                    
                    if catkin_ws:
                        bash_cmd = f"source /opt/ros/noetic/setup.bash && source {catkin_ws}/devel/setup.bash && {' '.join(cmd)}"
                    else:
                        bash_cmd = f"source /opt/ros/noetic/setup.bash && {' '.join(cmd)}"
                    
                    logger.debug(f"Executing with bash: {bash_cmd}")
                    
                    process = subprocess.run(
                        bash_cmd,
                        shell=True,
                        capture_output=True,
                        text=True,
                        timeout=180.0,
                        cwd=str(workspace_root),
                        env=env,
                        executable='/bin/bash'
                    )
                    
                    if process.stdout:
                        logger.info(f"Robot sequence stdout: {process.stdout}")
                    if process.stderr:
                        logger.warning(f"Robot sequence stderr: {process.stderr}")
                    
                    if process.returncode == 0:
                        logger.info(f"Robot sequence completed successfully: {source_square} -> {target_square}")
                        return True
                    else:
                        error_msg = f"Robot sequence failed with return code {process.returncode}"
                        if process.stderr:
                            error_msg += f": {process.stderr}"
                        logger.error(error_msg)
                        return False
                except subprocess.TimeoutExpired:
                    logger.error("Robot sequence timed out after 180 seconds")
                    return False
                except FileNotFoundError as e:
                    error_msg = f"Command not found: {e}. Is ROS installed and in PATH?"
                    logger.error(error_msg)
                    return False
                except Exception as e:
                    logger.error(f"Robot sequence error: {e}", exc_info=True)
                    return False
            
            loop = asyncio.get_event_loop()
            success = await loop.run_in_executor(None, run_robot_sequence)
            
            if success:
                await self.broadcast_to_all({
                    "type": "robot_sequence_complete",
                    "data": {
                        "source": source_square,
                        "target": target_square,
                        "message": f"Robot sequence completed: {source_square} -> {target_square or 'N/A'}"
                    }
                })
            else:
                await self.broadcast_to_all({
                    "type": "robot_sequence_failed",
                    "data": {
                        "source": source_square,
                        "target": target_square,
                        "error": "Robot sequence execution failed",
                        "message": f"Robot sequence failed. Check server logs for details. Script path: {script_path}"
                    }
                })
            
        except Exception as e:
            logger.error(f"Error executing robot sequence: {e}", exc_info=True)
            await self.broadcast_to_all({
                "type": "robot_sequence_failed",
                "data": {
                    "source": source_square,
                    "target": target_square,
                    "error": str(e),
                    "message": f"Robot sequence failed: {e}"
                }
            })
        finally:
            self.robot_sequence_running = False
    
    async def cleanup(self):
        """Clean up resources."""
        logger.info("Cleaning up bridge resources...")
        
        # Close all client connections
        if self.clients:
            await self.broadcast_to_all({
                "type": "server_shutdown",
                "data": {"message": "Server is shutting down"}
            })
            
            # Give clients time to receive the message
            await asyncio.sleep(1)
        
        # Stop chess engine
        if self.stockfish:
            self.stockfish.stop_engine()
        
        logger.info("Bridge cleanup completed")


if __name__ == "__main__":
    bridge = VisionGameplayBridge()
    
    try:
        print("Starting Vision-Gameplay Bridge...")
        asyncio.run(bridge.start_server())
    except KeyboardInterrupt:
        print("\nBridge stopped by user")
    except Exception as e:
        print(f"Bridge error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("Bridge shutdown complete")
