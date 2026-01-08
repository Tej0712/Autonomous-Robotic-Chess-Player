#!/usr/bin/env python3
"""
Chess Vision Detection Runner - Enhanced Fixed Version (updated)

- Compatible with updated EnhancedChessBoardDetector & EnhancedHomographyTransformer
- Larger, legible multi-panel UI (640x480 panels, resizable window)
- Live hotkeys:
    m   -> cycle detection method (auto -> specific -> next ...)
    o   -> back to auto method
    [ ] -> decrease/increase YOLO confidence threshold (0.15 .. 0.35)
    c   -> toggle corner overlay
    p   -> toggle piece overlay
    s   -> snapshot full artifact bundle
    q/ESC -> quit
"""

import sys
import os
import cv2
import logging
import time
import json
from pathlib import Path
import argparse
import numpy as np
from datetime import datetime
import gc
import traceback
from collections import deque

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))
sys.path.append(str(Path(__file__).parent / "src" / "websocket"))

# Vision components
from vision.enhanced_chessboard_detector import EnhancedChessBoardDetector
from vision.enhanced_homography_transformer import EnhancedHomographyTransformer
from vision.enhanced_calibration_system import EnhancedCalibrationSystem

# Chess engine
from chess_engine.stockfish_wrapper import StockfishWrapper
import chess

# Integration
from integration.enhanced_gameplay_integration import EnhancedGameplayIntegration
from integration.mj_control.mj_arm_controller import MujocoArm, ArmConfig
from integration.mj_control.board_kinematics import BoardKinematics
from integration.mj_control.move_executor import MoveExecutor, ExecConfig


# WebSocket integration for web interface
try:
    from vision_data_bridge import vision_bridge
    WEB_INTEGRATION_ENABLED = True
except ImportError:
    WEB_INTEGRATION_ENABLED = False
    print("Web integration not available (vision_data_bridge not found)")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FrameProcessor:
    """Fixed frame processor with improved stability, plus adaptive hooks."""

    def __init__(self, yolo_model=None, stockfish_skill=10):
        self.yolo_model = yolo_model
        self.detector = EnhancedChessBoardDetector()
        self.transformer = EnhancedHomographyTransformer(output_size=1200)
        self.calibration_system = EnhancedCalibrationSystem(output_size=1200)
        self.calibration_data = None

        # Chess engine
        self.chess_engine = StockfishWrapper(skill_level=stockfish_skill)
        self.chess_engine.start_engine()
        
        # --- MuJoCo arm + board wiring ---
        xml_path = str(Path(__file__).parent / "Mujoco_simulation" / "Mujoco_Demo" / "ur10e_2f85_pose_scene.xml")
        self.arm = MujocoArm(ArmConfig(
            xml_path=xml_path,
            ee_site="pinch",
            gripper_act="fingers_actuator",
        ))
        self.board_kin = BoardKinematics(
            self.arm.model, self.arm.data,
            board_body="chessboard",
            square_size=0.037,
            origin_square="a1",
            origin_offset=np.array([0, 0, 0.02]),
            x_dir=+1, y_dir=+1, yaw_rad=0.0,
        )
        self.move_exec = MoveExecutor(
            self.arm, self.board_kin,
            ExecConfig(secs_per_segment=0.6, preview=True)
        )
        # Enhanced gameplay integration
        self.gameplay_integration = EnhancedGameplayIntegration(
            yolo_weights_path=None,  # Will use default YOLO weights
            stockfish_skill=stockfish_skill
        )
        
        # Game state
        self.game_active = False
        self.user_color = None  # 'white' or 'black'
        self.current_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        self.previous_fen = None
        self.last_move_time = 0
        self.move_detection_threshold = 2.0  # seconds between move detections
        self.pending_stockfish_move = None
        
        # Move history and game tracking
        self.move_history = []
        self.game_start_time = None
        self.game_file_path = None
        self.move_number = 0

        # State
        self.last_successful_result = None
        self.consecutive_failures = 0
        self.processing_count = 0

        # Performance
        self.fps_counter = deque(maxlen=30)
        
        # Load existing calibration data
        self._load_calibration_data()

    def _load_calibration_data(self):
        """Load existing calibration data."""
        if self.calibration_system.load_calibration_data():
            # Apply camera calibration data to transformer
            if self.calibration_system.camera_matrix is not None and self.calibration_system.dist_coeffs is not None:
                self.transformer.set_camera_params(
                    self.calibration_system.camera_matrix,
                    self.calibration_system.dist_coeffs
                )
                logger.info("Applied camera calibration data to transformer")
            
            # Apply homography calibration data to transformer
            if self.calibration_system.board_corners:
                # Set the homography matrix directly instead of calibrating with None image
                self.transformer.homography_matrix = self.calibration_system.homography_matrix
                self.transformer.inverse_homography_matrix = np.linalg.inv(self.calibration_system.homography_matrix) if self.calibration_system.homography_matrix is not None else None
                self.transformer.has_homography = self.calibration_system.homography_matrix is not None
                self.transformer.is_calibrated = self.calibration_system.is_calibrated
                self.transformer.last_corners = self.calibration_system.board_corners
                logger.info("Loaded existing homography calibration data")
            else:
                logger.info("No board corners found in calibration data")
        else:
            logger.info("No existing calibration data found")
    
    def _refine_corners(self, image, corners):
        """Refine detected corners for better accuracy using sub-pixel corner detection."""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Convert corners to numpy array
            corners_array = np.array(corners, dtype=np.float32)
            
            # Define criteria for sub-pixel corner detection
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            
            # Refine corners with sub-pixel accuracy
            refined_corners = cv2.cornerSubPix(gray, corners_array, (5, 5), (-1, -1), criteria)
            
            # Convert back to list of tuples
            refined_corners_list = [(float(x), float(y)) for x, y in refined_corners]
            
            logger.debug(f"Refined corners: {refined_corners_list}")
            return refined_corners_list
            
        except Exception as e:
            logger.warning(f"Corner refinement failed: {e}")
            return corners

    def set_calibration(self, calibration_data):
        """Set camera calibration data."""
        self.calibration_data = calibration_data
        if calibration_data:
            self.transformer.set_camera_params(
                calibration_data['camera_matrix'],
                calibration_data['dist_coeffs']
            )
    
    def start_game(self, user_color='white'):
        """Start a new chess game."""
        # Use enhanced gameplay integration
        if self.gameplay_integration.start_game(user_color):
            self.game_active = True
            self.user_color = user_color
            self.current_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
            self.previous_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"  # Just the piece placement
            self.last_move_time = 0
            self.pending_stockfish_move = None
            
            # Initialize game tracking
            self.move_history = []
            self.game_start_time = datetime.now()
            self.move_number = 0
            
            # Create game file
            self._create_game_file()
            
            logger.info(f"Chess game started! User plays as {user_color}")
        else:
            logger.error("Failed to start chess game")
            self.game_active = False
    
    def stop_game(self):
        """Stop the current chess game."""
        if self.game_active:
            self._save_game_end()
        
        self.game_active = False
        self.user_color = None
        self.pending_stockfish_move = None
        self.move_history = []
        self.game_file_path = None
        logger.info("Chess game stopped")
    
    def _create_game_file(self):
        """Create a new game file to track moves."""
        try:
            # Create games directory if it doesn't exist
            games_dir = Path(__file__).parent / "test_results" / "chess_games"
            games_dir.mkdir(parents=True, exist_ok=True)
            
            # Create filename with timestamp
            timestamp = self.game_start_time.strftime("%Y%m%d_%H%M%S")
            filename = f"chess_game_{timestamp}_{self.user_color}.pgn"
            self.game_file_path = games_dir / filename
            
            # Write game header
            with open(self.game_file_path, 'w') as f:
                f.write(f"[Event \"Chess Vision Game\"]\n")
                f.write(f"[Site \"Computer Vision System\"]\n")
                f.write(f"[Date \"{self.game_start_time.strftime('%Y.%m.%d')}\"]\n")
                f.write(f"[Round \"1\"]\n")
                f.write(f"[White \"{'Human' if self.user_color == 'white' else 'Stockfish'}\"]\n")
                f.write(f"[Black \"{'Stockfish' if self.user_color == 'white' else 'Human'}\"]\n")
                f.write(f"[Result \"*\"]\n")
                f.write(f"[FEN \"{self.current_fen}\"]\n")
                f.write(f"[SetUp \"1\"]\n")
                f.write(f"\n")
            
            logger.info(f"Game file created: {self.game_file_path}")
            
        except Exception as e:
            logger.error(f"Error creating game file: {e}")
            self.game_file_path = None
    
    def _save_move(self, move_uci, player, fen_after):
        """Save a move to the game file."""
        try:
            if not self.game_file_path:
                return
            
            self.move_number += 1
            move_data = {
                'move_number': self.move_number,
                'move_uci': move_uci,
                'player': player,
                'fen_after': fen_after,
                'timestamp': datetime.now()
            }
            self.move_history.append(move_data)
            
            # Append move to game file
            with open(self.game_file_path, 'a') as f:
                if self.move_number == 1:
                    f.write(f"{self.move_number}. {move_uci}")
                elif player == 'white' or (self.user_color == 'white' and player == 'human'):
                    f.write(f" {self.move_number}. {move_uci}")
                else:
                    f.write(f" {move_uci}")
                f.write(" ")
            
            logger.info(f"Move saved: {move_uci} by {player}")
            
        except Exception as e:
            logger.error(f"Error saving move: {e}")
    
    def _save_game_end(self):
        """Save game end information."""
        try:
            if not self.game_file_path:
                return
            
            # Determine game result (for now, mark as ongoing)
            result = "*"  # Ongoing game
            
            # Update the result in the file
            with open(self.game_file_path, 'r') as f:
                content = f.read()
            
            # Replace the result line
            content = content.replace('[Result "*"]', f'[Result "{result}"]')
            
            with open(self.game_file_path, 'w') as f:
                f.write(content)
                f.write(f" {result}\n")
            
            logger.info(f"Game ended. File saved: {self.game_file_path}")
            
        except Exception as e:
            logger.error(f"Error saving game end: {e}")
    
    def _get_stockfish_move(self):
        """Get the best move from Stockfish."""
        try:
            if not self.game_active:
                return None
            
            logger.info("Getting Stockfish move...")
            
            # Use the basic wrapper which takes FEN string directly
            best_move = self.chess_engine.get_best_move(self.current_fen, time_limit=2.0)
            
            if best_move:
                self.pending_stockfish_move = best_move
                logger.info(f"Stockfish suggests: {best_move}")
                return best_move
            else:
                logger.warning("Stockfish returned no move")
                return None
                
        except Exception as e:
            logger.error(f"Error getting Stockfish move: {e}")
            return None
    
    def _detect_move_made(self, current_fen):
        """Detect if a move was made by comparing FEN strings."""
        if not self.game_active or not self.previous_fen:
            return False
        
        # Compare piece placement (first part of FEN)
        current_pieces = current_fen.split(' ')[0]
        previous_pieces = self.previous_fen.split(' ')[0]
        
        return current_pieces != previous_pieces
    
    def _process_user_move(self, detected_fen):
        """Process a user move and get Stockfish response."""
        try:
            if not self.game_active:
                return
            
            # Update game state
            self.previous_fen = self.current_fen
            self.current_fen = detected_fen
            self.last_move_time = time.time()
            
            logger.info(f"User move detected! New FEN: {detected_fen}")
            
            # Save user move (we need to determine the actual move from FEN difference)
            # For now, we'll save the FEN change
            self._save_move("user_move", "human", detected_fen)
            
            # Get Stockfish's response
            stockfish_move = self._get_stockfish_move()
            if stockfish_move:
                logger.info(f"Stockfish will play: {stockfish_move}")
                # Save Stockfish move
                self._save_move(stockfish_move, "stockfish", detected_fen)
                # Execute the move in MuJoCo (basic: no capture handling yet)
                try:
                    self.move_exec.execute_move(stockfish_move, captured=False)
                except Exception as exec_err:
                    logger.error(f"Move execution failed: {exec_err}")

            else:
                logger.warning("No Stockfish move available")
                
        except Exception as e:
            logger.error(f"Error processing user move: {e}")

    def process_frame(
        self,
        image,
        output_dir=None,
        save_files=True,
        detection_method: str = "auto",
        confidence_threshold: float = 0.25,
        force_method_override: bool = False,
        capture_move: bool = False,
    ):
        """Process a single frame with improved error handling + adaptive params."""
        results = {
            'success': False,
            'corners': None,
            'warped_board': None,
            'detected_pieces': [],
            'piece_fen': None,
            'piece_map': {},
            'error_message': '',
            'processing_time': 0,
            'detection_method': None
        }

        start_time = time.time()

        try:
            # Validate
            if image is None or image.size == 0:
                results['error_message'] = "Invalid input image"
                return results

            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif len(image.shape) != 3 or image.shape[2] != 3:
                results['error_message'] = f"Invalid image shape: {image.shape}"
                return results

            # ---- Step 1: Board corners (with adaptive hooks) ----
            logger.info("Detecting board corners...")

            # Feed adaptive params to detector (smoothed inside detector)
            try:
                self.detector.update_adaptive_params({
                    'confidence_threshold': float(confidence_threshold),
                    'detection_method': detection_method
                })
            except Exception as e:
                logger.debug(f"Adaptive param update skipped: {e}")

            # Use stored corners if available, otherwise detect
            if (self.calibration_system.board_corners and self.calibration_system.is_calibrated and 
                not force_method_override):
                # Use saved corners directly - trust the manual calibration
                saved_corners = self.calibration_system.board_corners
                logger.info("Using saved calibration corners")
                corners = saved_corners
                results['detection_method'] = 'saved_calibration'
            else:
                # Force method override or no saved calibration - use selected method
                if force_method_override:
                    logger.info(f"Force method override: using {detection_method}")
                else:
                    logger.info(f"No saved calibration: using {detection_method}")
                corners = self.detector.detect_board_corners(image, method=detection_method)
                
                # Set detection method for force override case
                if force_method_override:
                    if detection_method == "auto":
                        # For auto, use the actual method that succeeded
                        results['detection_method'] = self.detector.last_detection_method or 'auto'
                    else:
                        results['detection_method'] = detection_method
                else:
                    results['detection_method'] = detection_method

            if corners is None or len(corners) != 4:
                results['error_message'] = f"Corner detection failed: {len(corners) if corners else 0} corners"
                self.consecutive_failures += 1
                if save_files and output_dir:
                    self._save_failed_frame(image, results, output_dir)
                return results

            results['corners'] = corners
            # Detection method is now set in the corner detection logic above

            # ---- Step 2: Homography ----
            # Use saved homography if calibration exists and not forcing method override
            if (self.calibration_system.is_calibrated and 
                self.calibration_system.homography_matrix is not None and
                not force_method_override):
                # Use saved homography - don't recalibrate
                logger.info("Using saved homography calibration...")
                # Always ensure the transformer has the correct homography matrix
                self.transformer.homography_matrix = self.calibration_system.homography_matrix
                self.transformer.inverse_homography_matrix = np.linalg.inv(self.calibration_system.homography_matrix)
                self.transformer.has_homography = True
                self.transformer.is_calibrated = True
                self.transformer.last_corners = corners
                logger.info(f"Applied saved homography matrix with corners: {corners}")
            else:
                # Force method override or no saved calibration - must calculate homography
                if force_method_override:
                    logger.info(f"Force method override: calculating homography with {detection_method} corners...")
                else:
                    logger.info(f"No saved calibration: calculating homography with {detection_method} corners...")
                success = self.transformer.calibrate(image, corners)
                if not success:
                    results['error_message'] = "Homography calibration failed"
                    self.consecutive_failures += 1
                    if save_files and output_dir:
                        self._save_failed_frame(image, results, output_dir)
                    return results

            # ---- Step 3: Bird's-eye ----
            logger.info("Generating bird's eye view...")
            warped = self.transformer.transform_to_birdseye(image)
            if warped is None:
                results['error_message'] = "Bird's eye transformation failed"
                self.consecutive_failures += 1
                if save_files and output_dir:
                    self._save_failed_frame(image, results, output_dir)
                return results
            results['warped_board'] = warped

            # ---- Step 4: YOLO pieces ----
            if self.yolo_model is not None:
                logger.info("Running YOLO piece detection...")
                try:
                    yolo_results = self.yolo_model.predict(
                        source=image,
                        imgsz=640,
                        conf=float(confidence_threshold),
                        verbose=False
                    )
                    detected_pieces = []
                    for r in yolo_results:
                        if r.boxes is None:
                            continue
                        for box in r.boxes:
                            try:
                                xyxy = box.xyxy[0].cpu().numpy()
                                conf = float(box.conf[0].cpu().numpy())
                                cls = int(box.cls[0].cpu().numpy())
                                label = r.names[cls]
                                detected_pieces.append((label, tuple(xyxy), conf))
                            except Exception as e:
                                logger.warning(f"Error processing YOLO box: {e}")

                    results['detected_pieces'] = detected_pieces
                    logger.info(f"Detected {len(detected_pieces)} pieces")

                    # ---- Step 4.5: Fallback detection if YOLO failed or incomplete ----
                    fallback_used = False
                    if len(detected_pieces) < 8:  # Less than half the pieces detected
                        logger.info(f"Only {len(detected_pieces)} pieces detected, trying fallback detection...")
                        try:
                            from src.vision.fallback_detection_system import FallbackDetectionSystem
                            fallback_system = FallbackDetectionSystem()
                            
                            # Use the new fallback detection system
                            fallback_result = fallback_system.detect_board_state(warped, detected_pieces)
                            
                            if fallback_result['success']:
                                if fallback_result.get('pawn_fallback_used', False):
                                    logger.info("Pawn fallback mechanism activated")
                                    fallback_used = True
                                    # Update the piece_fen with fallback result
                                    results['piece_fen'] = fallback_result['fen']
                                    results['pawn_fallback_used'] = True
                                    results['fallback_active'] = True
                                    results['detection_method'] = 'pawn_fallback'
                                else:
                                    logger.info(f"Fallback detected {len(fallback_result.get('movements', []))} piece movements")
                                    # Convert fallback movements to detected pieces
                                    for movement in fallback_result.get('movements', []):
                                        if movement.get('piece_type') != 'unknown':
                                            detected_pieces.append((
                                                movement['piece_type'],
                                                movement.get('bbox', (0, 0, 0, 0)),
                                                0.5  # Lower confidence for fallback
                                            ))
                                    logger.info(f"Fallback detection added {len(fallback_result.get('movements', []))} pieces")
                        except Exception as e:
                            logger.warning(f"Fallback detection failed: {e}")
                    
                    # Also try movement-based fallback if no pieces detected at all
                    if len(detected_pieces) == 0 and hasattr(self, 'last_frame_data'):
                        logger.info("YOLO detected 0 pieces, trying movement-based fallback...")
                        try:
                            from src.vision.fallback_detection_system import FallbackDetectionSystem
                            fallback_system = FallbackDetectionSystem()
                            
                            current_frame_data = {
                                'image': warped,
                                'corners': corners,
                                'detections': detected_pieces,
                                'timestamp': time.time()
                            }
                            
                            fallback_result = fallback_system.detect_piece_movements(current_frame_data, self.last_frame_data)
                            if fallback_result['success'] and fallback_result['movements_detected']:
                                logger.info(f"Movement fallback detected {len(fallback_result['movements'])} piece movements")
                                # Convert fallback movements to detected pieces
                                for movement in fallback_result['movements']:
                                    if movement.get('piece_type') != 'unknown':
                                        detected_pieces.append((
                                            movement['piece_type'],
                                            movement.get('bbox', (0, 0, 0, 0)),
                                            0.5  # Lower confidence for fallback
                                        ))
                                logger.info(f"Movement fallback added {len(fallback_result['movements'])} pieces")
                        except Exception as e:
                            logger.warning(f"Movement fallback detection failed: {e}")
                    
                    # Store current frame data for next comparison
                    self.last_frame_data = {
                        'image': warped,
                        'corners': corners,
                        'detections': detected_pieces,
                        'timestamp': time.time()
                    }

                    # ---- Step 5: FEN mapping ----
                    if detected_pieces:
                        try:
                            from vision.pipeline.fen_pipeline import fen_from_yolo
                            pipeline_results = fen_from_yolo(
                                image, detected_pieces, corners,
                                board_size=self.transformer.output_size[0]
                                if isinstance(self.transformer.output_size, tuple)
                                else self.transformer.output_size
                            )
                            results.update(pipeline_results)
                            # Copy 'fen' to 'piece_fen' for compatibility
                            if 'fen' in pipeline_results:
                                results['piece_fen'] = pipeline_results['fen']
                        except Exception as e:
                            logger.warning(f"FEN generation failed: {e}")
                            results['piece_fen'] = "8/8/8/8/8/8/8/8"
                    else:
                        results['piece_fen'] = "8/8/8/8/8/8/8/8"

                except Exception as e:
                    logger.warning(f"YOLO detection failed: {e}")
                    results['detected_pieces'] = []
                    results['piece_fen'] = "8/8/8/8/8/8/8/8"

            # ---- Step 6: Chess Game Logic ----
            if self.game_active and results.get('piece_fen'):
                detected_fen = results['piece_fen']
                
                # If capture_move is True (user pressed 's'), process the move
                if capture_move:
                    if self._detect_move_made(detected_fen):
                        self._process_user_move(detected_fen)
                    else:
                        logger.info("No move detected in current frame")
                
                # Add game state to results
                results['game_active'] = self.game_active
                results['user_color'] = self.user_color
                results['current_fen'] = self.current_fen
                results['pending_stockfish_move'] = self.pending_stockfish_move

            # Success
            results['success'] = True
            self.consecutive_failures = 0
            self.last_successful_result = results.copy()

            if save_files and output_dir:
                self._save_successful_frame(image, results, output_dir)

        except Exception as e:
            results['error_message'] = f"Processing failed: {str(e)[:100]}"
            logger.error(f"Processing error: {e}")
            logger.error(traceback.format_exc())
            self.consecutive_failures += 1
            if save_files and output_dir:
                self._save_failed_frame(image, results, output_dir)
        finally:
            results['processing_time'] = time.time() - start_time
            self.processing_count += 1
            if self.processing_count % 50 == 0:
                gc.collect()

        return results

    def _save_successful_frame(self, image, results, output_dir):
        """Save successful frame outputs."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            if results['corners']:
                corner_viz = self.detector.visualize_corners(image, results['corners'])
                cv2.imwrite(str(output_dir / "01_corners_detected.jpg"), corner_viz)

            if results['warped_board'] is not None:
                cv2.imwrite(str(output_dir / "02_birdseye_view.jpg"), results['warped_board'])
                try:
                    grid_overlay = self.transformer.draw_precise_grid(results['warped_board'].copy())
                    cv2.imwrite(str(output_dir / "03_grid_overlay.jpg"), grid_overlay)
                except Exception as e:
                    logger.warning(f"Grid overlay failed to save: {e}")

            # Enhanced results file with FEN summary and board mapping
            with open(str(output_dir / "04_results.txt"), 'w') as f:
                f.write("Chess Board Analysis Results\n")
                f.write("=" * 40 + "\n\n")
                f.write(f"Status: SUCCESS\n")
                f.write(f"Detection Method: {results.get('detection_method', 'Unknown')}\n")
                f.write(f"Corners: 4\n")
                f.write(f"Pieces Detected: {len(results['detected_pieces'])}\n")
                f.write(f"FEN: {results.get('piece_fen', 'Not generated')}\n")
                f.write(f"Processing Time: {results.get('processing_time', 0):.3f}s\n")
                
                if results['detected_pieces']:
                    f.write("\nDetected Pieces:\n")
                    for i, (label, bbox, conf) in enumerate(results['detected_pieces'], 1):
                        x1, y1, x2, y2 = [int(c) for c in bbox]
                        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                        f.write(f"  {i}. {label} (conf: {conf:.3f}) at ({center_x}, {center_y})\n")
            
            # Create enhanced FEN summary and board mapping file
            with open(str(output_dir / "05_fen_board_mapping.txt"), 'w') as f:
                f.write("FEN SUMMARY & BOARD MAPPING\n")
                f.write("=" * 50 + "\n\n")
                
                # FEN Analysis
                fen = results.get('piece_fen', '8/8/8/8/8/8/8/8')
                f.write(f"FEN String: {fen}\n")
                f.write(f"Board State: {'Empty Board' if fen == '8/8/8/8/8/8/8/8' else 'Pieces Present'}\n\n")
                
                # Board mapping visualization
                f.write("BOARD MAPPING (8x8 Chess Board):\n")
                f.write("   a  b  c  d  e  f  g  h\n")
                f.write("  " + "-" * 24 + "\n")
                
                # Parse FEN to create board visualization
                fen_rows = fen.split('/')
                for rank_idx, fen_row in enumerate(fen_rows):
                    rank = 8 - rank_idx  # Chess ranks go 8,7,6,5,4,3,2,1
                    f.write(f"{rank} |")
                    
                    file_idx = 0
                    for char in fen_row:
                        if char.isdigit():
                            # Empty squares
                            for _ in range(int(char)):
                                f.write(" . ")
                                file_idx += 1
                        else:
                            # Piece
                            f.write(f" {char} ")
                            file_idx += 1
                    f.write("|\n")
                f.write("  " + "-" * 24 + "\n")
                f.write("   a  b  c  d  e  f  g  h\n\n")
                
                # Piece mapping to squares
                if results['detected_pieces']:
                    f.write("PIECE LOCATIONS:\n")
                    f.write("-" * 20 + "\n")
                    for i, (label, bbox, conf) in enumerate(results['detected_pieces'], 1):
                        x1, y1, x2, y2 = [int(c) for c in bbox]
                        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                        
                        # Try to map to chess square if transformer is available
                        square_info = "Unknown square"
                        if hasattr(self, 'transformer') and self.transformer.is_calibrated:
                            try:
                                # This would need the transformer to have a method to convert pixel to square
                                square_info = f"Pixel ({center_x}, {center_y})"
                            except:
                                square_info = f"Pixel ({center_x}, {center_y})"
                        
                        f.write(f"{i}. {label} - {square_info} (conf: {conf:.3f})\n")
                else:
                    f.write("No pieces detected on the board.\n")

            # YOLO piece detection visualization (always generated)
            yolo_viz = image.copy()
            
            if results['detected_pieces']:
                # Draw detected pieces
                for i, (label, bbox, conf) in enumerate(results['detected_pieces'], 1):
                    try:
                        x1, y1, x2, y2 = [int(c) for c in bbox]
                        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                        
                        # Color coding for different piece types
                        if 'white' in label.lower():
                            color = (255, 255, 255)  # White
                            text_color = (0, 0, 0)   # Black text
                        elif 'black' in label.lower():
                            color = (0, 0, 0)        # Black
                            text_color = (255, 255, 255)  # White text
                        else:
                            color = (0, 255, 0)      # Green for unknown
                            text_color = (255, 255, 255)
                        
                        # Draw bounding box
                        cv2.rectangle(yolo_viz, (x1, y1), (x2, y2), color, 3)
                        
                        # Draw center point
                        cv2.circle(yolo_viz, (center_x, center_y), 5, (0, 0, 255), -1)
                        
                        # Draw piece number
                        cv2.circle(yolo_viz, (x1 + 15, y1 + 15), 12, color, -1)
                        cv2.putText(yolo_viz, str(i), (x1 + 10, y1 + 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2)
                        
                        # Draw label and confidence
                        label_text = f"{label}: {conf:.2f}"
                        cv2.putText(yolo_viz, label_text, (x1, y1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        
                    except Exception as e:
                        logger.warning(f"Error drawing piece {i}: {e}")
                        pass
                
                # Add detection summary
                pieces_count = len(results['detected_pieces'])
                cv2.putText(yolo_viz, f"YOLO Detected: {pieces_count} pieces", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            else:
                # No pieces detected - add "no detection" overlay
                cv2.putText(yolo_viz, "YOLO Detected: 0 pieces", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                cv2.putText(yolo_viz, "No chess pieces found", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            # Always save YOLO detection output
            cv2.imwrite(str(output_dir / "05_yolo_detection.jpg"), yolo_viz)
            
            # Enhanced piece detection visualization (if pieces detected)
            if results['detected_pieces']:
                cv2.imwrite(str(output_dir / "06_piece_detection.jpg"), yolo_viz)
                
                # Bird's eye view with piece detection (if available)
                if results['warped_board'] is not None:
                    try:
                        birdseye_pieces = results['warped_board'].copy()
                        # Add grid overlay
                        if hasattr(self, 'transformer') and self.transformer.is_calibrated:
                            birdseye_pieces = self.transformer.draw_precise_grid(birdseye_pieces)
                        
                        # Note: This would need warped piece coordinates, which requires additional processing
                        # For now, just save the grid overlay as a reference
                        cv2.imwrite(str(output_dir / "07_board_mapping_visual.jpg"), birdseye_pieces)
                        
                    except Exception as e:
                        logger.warning(f"Error creating board mapping visual: {e}")
            
            else:
                # Create empty board visualization even if no pieces detected
                if results['warped_board'] is not None:
                    try:
                        empty_board = results['warped_board'].copy()
                        if hasattr(self, 'transformer') and self.transformer.is_calibrated:
                            empty_board = self.transformer.draw_precise_grid(empty_board)
                        cv2.imwrite(str(output_dir / "06_empty_board_mapping.jpg"), empty_board)
                    except Exception as e:
                        logger.warning(f"Error creating empty board visual: {e}")

            logger.info(f"Saved successful frame outputs to {output_dir}")

        except Exception as e:
            logger.error(f"Error saving outputs: {e}")

    def _save_failed_frame(self, image, results, output_dir):
        """Save failed frame for debugging."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            cv2.imwrite(str(output_dir / "00_raw_image.jpg"), image)
            with open(str(output_dir / "00_failure_report.txt"), 'w') as f:
                f.write("FRAME PROCESSING FAILURE\n")
                f.write("=" * 30 + "\n\n")
                f.write(f"Error: {results.get('error_message', 'Unknown')}\n")
                f.write(f"Corners Detected: {len(results.get('corners', [])) if results.get('corners') else 0}\n")
                f.write(f"Processing Time: {results.get('processing_time', 0):.3f}s\n")
                f.write(f"Consecutive Failures: {self.consecutive_failures}\n")
                f.write(f"\nImage Info:\n")
                f.write(f"  Shape: {image.shape}\n")
                f.write(f"  Type: {image.dtype}\n")
                f.write(f"  Min/Max: {image.min()}/{image.max()}\n")

            if results.get('corners') and len(results['corners']) > 0:
                corner_viz = self.detector.visualize_corners(image, results['corners'])
                cv2.imwrite(str(output_dir / "01_partial_corners.jpg"), corner_viz)

            logger.info(f"Saved failed frame to {output_dir}")
        except Exception as e:
            logger.error(f"Error saving failed frame: {e}")


def find_yolo_weights():
    """Find available YOLO weights in the project."""
    possible_paths = [
        "Model/Retrained_best.pt",
    ]
    for path in possible_paths:
        full_path = Path(__file__).parent / path
        if full_path.exists():
            logger.info(f"Found YOLO weights: {full_path}")
            return str(full_path)
    logger.warning("No YOLO weights found, using default")
    return None


def load_calibration():
    """Load the most recent camera calibration data."""
    calibration_dir = Path(__file__).parent / "test_results" / "camera_calibration"
    if not calibration_dir.exists():
        return None
    calibration_files = list(calibration_dir.glob("calibration_*.npz"))
    if not calibration_files:
        return None
    latest_file = max(calibration_files, key=lambda x: x.stat().st_mtime)
    try:
        data = np.load(str(latest_file))
        calibration_data = {
            'camera_matrix': data['camera_matrix'],
            'dist_coeffs': data['dist_coeffs'],
            'mean_error': float(data['mean_error']),
            'num_images': int(data['num_images']),
            'timestamp': str(data['timestamp'])
        }
        logger.info(f"Loaded calibration from {latest_file}")
        return calibration_data
    except Exception as e:
        logger.warning(f"Failed to load calibration: {e}")
        return None


def enumerate_available_cameras(max_cameras=10):
    """Enumerate available cameras and test their availability (fixed to avoid GStreamer errors)."""
    import platform
    import os
    
    available_cameras = []
    print("Scanning for available cameras...")
    
    if platform.system() == "Linux":
        os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
    
    test_ids = [0, 2, 4, 6, 8, 10]
    
    for camera_id in test_ids:
        cap = None
        try:
            cap = initialize_camera(camera_id)
            if cap is not None:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                camera_name = f"Camera {camera_id} ({width}x{height} @ {fps:.1f}fps)"
                available_cameras.append((camera_id, True, camera_name))
                logger.info(f"Found available camera: {camera_name}")
                cap.release()
        except Exception as e:
            logger.debug(f"Camera {camera_id} test failed: {e}")
            if cap:
                cap.release()

    if not available_cameras:
        logger.warning("No cameras found")
        print("No cameras detected. Make sure your external webcam is connected.")
    return available_cameras


def initialize_camera(camera_id=0):
    """Initialize camera connection with enhanced error handling (fixed for external webcam)."""
    try:
        from vision.camera_utils import initialize_camera_robust
        
        cap = initialize_camera_robust(camera_id)
        if cap is None:
            print(f"Failed to open camera {camera_id}")
        
        return cap
    except ImportError:
        import platform
        import os
        
        cap = None
        try:
            system = platform.system()
            
            backend_priority = []
            if system == "Linux":
                backend_priority = [
                    (cv2.CAP_V4L2, "V4L2"),
                    (cv2.CAP_ANY, "ANY"),
                ]
                os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
            else:
                backend_priority = [
                    (cv2.CAP_ANY, "ANY"),
                ]
            
            for backend_id, backend_name in backend_priority:
                try:
                    if backend_id == cv2.CAP_ANY:
                        cap = cv2.VideoCapture(camera_id)
                    else:
                        cap = cv2.VideoCapture(camera_id, backend_id)
                    
                    logger.info(f"Attempting to connect to camera {camera_id} ({backend_name} backend)")
                    
                    if cap.isOpened():
                        ret, test_frame = cap.read()
                        if ret and test_frame is not None:
                            logger.info(f"Successfully opened camera {camera_id} with {backend_name} backend")
                            break
                        else:
                            cap.release()
                            cap = None
                            logger.warning(f"Camera {camera_id} opened but failed to read test frame with {backend_name}")
                    else:
                        if cap:
                            cap.release()
                            cap = None
                        logger.warning(f"Failed to open camera {camera_id} with {backend_name} backend")
                except Exception as e:
                    if cap:
                        cap.release()
                        cap = None
                    logger.warning(f"Exception with {backend_name} backend: {e}")
                    continue
            
            if cap is None or not cap.isOpened():
                logger.error(f"Failed to open camera {camera_id} with all backends")
                print(f"Failed to open camera {camera_id}")
                return None

            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
            except Exception as e:
                logger.warning(f"Could not set camera properties: {e}")

            ret, test_frame = cap.read()
            if not ret or test_frame is None:
                logger.error("Camera opened but failed to read test frame")
                cap.release()
                return None

            logger.info(f"Camera {camera_id} initialized successfully")
            logger.info(f"Resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
            return cap

        except Exception as e:
            logger.error(f"Camera initialization error: {e}")
            if cap:
                cap.release()
            return None


def create_multi_panel_display(
    frame,
    results,
    detector,
    transformer,
    show_corners=True,
    show_pieces=True,
    processing_interval=3.0,
    last_process_time=0.0,
    fps=0.0,
    ui_method="auto",
    ui_conf=0.25,
    calibration_system=None,
    auto_capture_enabled=False,
    auto_capture_interval=3.0,
    last_auto_capture_time=0.0,
):
    """Create a multi-panel display with bigger panels and clearer text."""
    try:
        # Balanced panels for 3x2 layout - readable but fits on screen
        panel_width = 480
        panel_height = 360
        margin = 16

        canvas_width = panel_width * 3 + margin * 4
        canvas_height = panel_height * 2 + margin * 3
        canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)

        # ---------- Panel 1: Original + corners ----------
        panel1 = frame.copy()
        if results['success'] and results.get('corners') and show_corners:
            panel1 = detector.visualize_corners(panel1, results['corners'])

        cv2.putText(panel1, "1. Camera Feed", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        status_color = (0, 255, 0) if results['success'] else (0, 0, 255)
        status_text = "DETECTED" if results['success'] else "SEARCHING"
        cv2.putText(panel1, status_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

        # method + fps
        meth = results.get('detection_method') or ui_method
        cv2.putText(panel1, f"Method: {meth}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(panel1, f"FPS: {fps:.1f}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
        # Calibration status
        if calibration_system:
            calibration_status = "CALIBRATED" if calibration_system.is_calibrated else "NOT CALIBRATED"
            calibration_color = (0, 255, 0) if calibration_system.is_calibrated else (0, 0, 255)
            cv2.putText(panel1, f"Calibration: {calibration_status}", (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, calibration_color, 2)
        
        # Auto-capture status
        auto_capture_status = "ON" if auto_capture_enabled else "OFF"
        auto_capture_color = (0, 255, 0) if auto_capture_enabled else (128, 128, 128)
        next_capture = max(0, auto_capture_interval - (time.time() - last_auto_capture_time)) if auto_capture_enabled else 0
        if auto_capture_enabled:
            cv2.putText(panel1, f"Auto-capture: {auto_capture_status} ({next_capture:.1f}s)", (10, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, auto_capture_color, 2)
        else:
            cv2.putText(panel1, f"Auto-capture: {auto_capture_status}", (10, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, auto_capture_color, 2)

        panel1_resized = cv2.resize(panel1, (panel_width, panel_height))
        canvas[margin:margin+panel_height, margin:margin+panel_width] = panel1_resized

        # ---------- Panel 2: Bird's eye ----------
        if results['success'] and results.get('warped_board') is not None:
            panel2 = results['warped_board'].copy()
            if transformer and getattr(transformer, "has_homography", False):
                try:
                    panel2 = transformer.draw_precise_grid(panel2)
                except Exception:
                    pass
        else:
            panel2 = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
            cv2.putText(panel2, "Waiting for detection", (60, panel_height//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (128, 128, 128), 2)

        cv2.putText(panel2, "2. Bird's Eye View", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        
        # Show homography and intrinsics status
        homography_status = "READY" if transformer and getattr(transformer, "has_homography", False) else "NO"
        intrinsics_status = "LOADED" if transformer and getattr(transformer, "has_intrinsics", False) else "NO"
        
        cv2.putText(panel2, f"HOMOGRAPHY: {homography_status}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if homography_status == "READY" else (0, 0, 255), 2)
        cv2.putText(panel2, f"INTRINSICS: {intrinsics_status}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if intrinsics_status == "LOADED" else (0, 0, 255), 2)

        panel2_resized = cv2.resize(panel2, (panel_width, panel_height))
        canvas[margin:margin+panel_height, margin*2+panel_width:margin*2+panel_width*2] = panel2_resized

        # ---------- Panel 3: Piece detection ----------
        panel3 = frame.copy()
        if results['success'] and results.get('detected_pieces') and show_pieces:
            for label, bbox, conf in results['detected_pieces']:
                try:
                    x1, y1, x2, y2 = [int(c) for c in bbox]
                    cv2.rectangle(panel3, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(panel3, f"{label}: {conf:.2f}", (x1, max(20, y1-10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                except Exception:
                    pass

        cv2.putText(panel3, "3. Piece Detection", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(panel3, f"Pieces: {len(results.get('detected_pieces', []))}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(panel3, f"YOLO conf: {ui_conf:.2f}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        panel3_resized = cv2.resize(panel3, (panel_width, panel_height))
        canvas[margin:margin+panel_height, margin*3+panel_width*2:margin*3+panel_width*3] = panel3_resized

        # ---------- Panel 4: Analysis ----------
        panel4 = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
        cv2.putText(panel4, "4. Analysis", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        y_offset = 80
        status = "SUCCESS" if results['success'] else "PROCESSING"
        color = (0, 255, 0) if results['success'] else (0, 200, 255)
        cv2.putText(panel4, f"Status: {status}", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        y_offset += 35

        if results.get('piece_fen'):
            fen = results['piece_fen']
            if len(fen) > 60:
                fen = fen[:60] + "..."
            cv2.putText(panel4, f"FEN: {fen}", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y_offset += 35

        if results.get('processing_time'):
            cv2.putText(panel4, f"Time: {results['processing_time']:.3f}s", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            y_offset += 35

        if not results['success']:
            next_retry = max(0, processing_interval - (time.time() - last_process_time))
            cv2.putText(panel4, f"Next retry: {next_retry:.1f}s", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 0), 2)

        panel4_resized = cv2.resize(panel4, (panel_width, panel_height))
        canvas[margin*2+panel_height:margin*2+panel_height*2, margin:margin+panel_width] = panel4_resized

        # ---------- Panel 5: Grid overlay on original ----------
        panel5 = frame.copy()
        if results['success'] and transformer and transformer.is_calibrated:
            try:
                for row in range(8):
                    for col in range(8):
                        center = transformer.get_square_center(row, col)
                        if center:
                            cv2.circle(panel5, (int(center[0]), int(center[1])), 4, (0, 255, 0), -1)
            except Exception:
                pass

        cv2.putText(panel5, "5. Grid Mapping", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        grid_status = "ACTIVE" if (results['success'] and transformer and transformer.is_calibrated) else "INACTIVE"
        cv2.putText(panel5, f"Grid: {grid_status}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        panel5_resized = cv2.resize(panel5, (panel_width, panel_height))
        canvas[margin*2+panel_height:margin*2+panel_height*2, margin*2+panel_width:margin*2+panel_width*2] = panel5_resized

        # ---------- Panel 6: Controls ----------
        panel6 = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
        cv2.putText(panel6, "6. Controls", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        controls = [
            "q/ESC  - Quit",
            "s      - Manual capture",
            "a      - Toggle auto-capture",
            "g      - Stop game & save",
            "c      - Toggle corner overlay",
            "p      - Toggle piece overlay",
            "m      - Cycle detection method",
            "o      - Set method to 'auto'",
            "u      - Use saved calibration",
            "r      - Recalibrate",
            "[ / ]  - YOLO conf - / +",
        ]
        y = 60
        for control in controls:
            cv2.putText(panel6, control, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
            y += 25

        cv2.putText(panel6, f"Method: {meth}", (10, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(panel6, f"Conf: {ui_conf:.2f}", (10, y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Game information
        if results.get('game_active'):
            y_game = y + 70
            cv2.putText(panel6, "GAME ACTIVE", (10, y_game),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(panel6, f"You: {results.get('user_color', 'N/A').upper()}", (10, y_game + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
            if results.get('pending_stockfish_move'):
                cv2.putText(panel6, f"Stockfish: {results.get('pending_stockfish_move')}", (10, y_game + 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 128, 0), 2)

        panel6_resized = cv2.resize(panel6, (panel_width, panel_height))
        canvas[margin*2+panel_height:margin*2+panel_height*2, margin*3+panel_width*2:margin*3+panel_width*3] = panel6_resized

        return canvas

    except Exception as e:
        logger.error(f"Display error: {e}")
        error_frame = frame.copy()
        cv2.putText(error_frame, "Display Error", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return error_frame


def run_live_camera_detection(camera_id=0, processing_interval=3.0, multi_panel=True):
    """Run live camera detection with real-time processing."""
    print("\n" + "="*60)
    print("    LIVE CAMERA DETECTION - FIXED")
    print("="*60)
    print("Starting live camera detection with YOLO piece detection...")
    print(f"Processing frames every {processing_interval} seconds")
    if WEB_INTEGRATION_ENABLED:
        print("Web Integration: ENABLED - streaming to http://localhost:8080")
    print("Hotkeys: q/ESC quit | s capture move | a toggle auto-capture | c corners | p pieces | m method | o auto | u use saved | r recalibrate | [ ] conf | k corner mapping")
    print()

    # Camera
    cap = initialize_camera(camera_id)
    if cap is None:
        return

    # YOLO
    yolo_weights = find_yolo_weights()
    yolo_model = None
    if yolo_weights:
        try:
            from ultralytics import YOLO
            yolo_model = YOLO(yolo_weights)
            logger.info("YOLO model loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load YOLO model: {e}")

    # Processor
    processor = FrameProcessor(yolo_model)

    # Calibration is now handled before calling this function
    # No need to check calibration here as it's already ensured
    # Legacy calibration loading removed - using EnhancedCalibrationSystem instead
    
    # No chess game in run.py - use gameplay.py for chess functionality
    print("\n" + "="*60)
    print("    LIVE DETECTION MODE")
    print("="*60)
    print("Starting live detection mode.")
    print("Use 's' to capture and process frames.")
    print("Run 'python3 gameplay.py' in another terminal for chess gameplay.")
    print()

    # UI flags/state
    show_corners = True
    show_pieces = True
    frame_count = 0

    # Detection method & conf live controls
    methods = processor.detector.detection_methods[:]  # known methods order
    selected_method = "auto"  # or a concrete method from the list
    method_idx = 0
    conf_threshold = 0.25
    force_method_override = False  # Flag to force using selected method instead of saved calibration

    # Loop timing & fps
    last_process_time = 0
    last_results = {
        'success': False,
        'error_message': 'Initializing...',
        'corners': None,
        'warped_board': None,
        'detected_pieces': [],
        'piece_fen': None,
        'processing_time': 0
    }
    fps_counter = deque(maxlen=30)
    
    # Automatic frame capture settings
    auto_capture_enabled = True
    auto_capture_interval = 3.0  # seconds
    last_auto_capture_time = time.time()  # Initialize to current time to prevent immediate trigger
    
    def save_frame_for_processing(frame, processor, save_files=True, is_auto=False):
        """Helper function to save frame and process it for gameplay/webapp."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")  # Include microseconds for uniqueness
        capture_type = "auto" if is_auto else "manual"
        save_dir = Path(__file__).parent / "test_results" / "live_detection" / f"frame_{capture_type}_{timestamp}"
        
        results = processor.process_frame(
            frame, save_dir, save_files=save_files,
            detection_method=selected_method,
            confidence_threshold=conf_threshold,
            force_method_override=force_method_override,
            capture_move=False
        )
        
        if results['success']:
            if is_auto:
                logger.debug(f"[AUTO-CAPTURE] Frame saved to: {save_dir}")
            else:
                print(f"[SAVED] Frame saved to: {save_dir}")
            
            # Convert numpy types to Python types for JSON serialization
            def convert_numpy_types(obj):
                """Recursively convert numpy types to standard Python types for JSON serialization."""
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, (np.float32, np.float64, np.floating)):
                    return float(obj)
                elif isinstance(obj, (np.int32, np.int64, np.integer)):
                    return int(obj)
                elif isinstance(obj, dict):
                    return {key: convert_numpy_types(value) for key, value in obj.items()}
                elif isinstance(obj, (list, tuple)):
                    return [convert_numpy_types(item) for item in obj]
                elif obj is None:
                    return None
                else:
                    return obj
            
            # Create vision results structure for enhanced integration
            fallback_used = (len(results.get('detected_pieces', [])) > 0 and 
                           any(conf < 0.6 for _, _, conf in results.get('detected_pieces', [])))
            
            vision_results = {
                'success': results['success'],
                'fen': results.get('piece_fen'),
                'confidence': 0.8 if results['success'] else 0.0,
                'method_used': results.get('detection_method', 'unknown'),
                'fallback_active': fallback_used,
                'detected_pieces': convert_numpy_types(results.get('detected_pieces', [])),
                'corners': convert_numpy_types(results.get('corners')),
                'error_message': results.get('error_message', '')
            }
            
            gameplay_data = {
                'timestamp': time.time(),
                'vision_results': vision_results,
                'frame_path': str(save_dir),
                'capture_type': capture_type
            }
            
            # Process frame data through enhanced gameplay integration
            if processor.gameplay_integration:
                if not is_auto:
                    logger.info(f"Sending frame data to enhanced integration: {gameplay_data}")
                processing_results = processor.gameplay_integration.process_frame_data(gameplay_data)
                
                if processing_results['success']:
                    if not is_auto:
                        print(f"[SUCCESS] Frame processed - Method: {processing_results['method_used']}")
                    if processing_results['move_detected']:
                        logger.info(f"[MOVE] Move detected: {processing_results['move_uci']}")
                        if not is_auto:
                            print(f"[MOVE] Move detected: {processing_results['move_uci']}")
                            print(f"[CONFIDENCE] {processing_results['confidence']:.2f}")
                    if processing_results['fallback_active']:
                        if not is_auto:
                            print("[FALLBACK] Using fallback detection")
                else:
                    if not is_auto:
                        print(f"[ERROR] Frame processing failed: {processing_results['error_message']}")
            
            # Always save frame data to JSON file for gameplay.py and webapp
            gameplay_dir = Path(__file__).parent / "gameplay_data"
            gameplay_dir.mkdir(exist_ok=True)
            gameplay_file = gameplay_dir / "latest_frame_data.json"
            
            with open(gameplay_file, 'w') as f:
                json.dump(gameplay_data, f, indent=2)
            
            if not is_auto:
                print("[SENT] Frame data sent to gameplay.py")
                print("[INFO] Run 'python3 gameplay.py' in another terminal to process this frame")
            
            return True
        else:
            if not is_auto:
                print(f"[ERROR] Failed to save frame: {results['error_message']}")
            return False

    try:
        print("Camera feed starting... Press 'q' to quit.")
        if auto_capture_enabled:
            print(f"[AUTO-CAPTURE] Enabled - capturing frames every {auto_capture_interval} seconds")
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                logger.warning("Failed to read frame from camera, retrying...")
                time.sleep(0.1)
                continue

            frame_count += 1

            # FPS
            now = time.time()
            fps_counter.append(now)
            if len(fps_counter) > 1:
                fps = len(fps_counter) / (fps_counter[-1] - fps_counter[0])
            else:
                fps = 0.0

            # Send camera feed to web interface (if enabled)
            if WEB_INTEGRATION_ENABLED:
                try:
                    vision_bridge.save_camera_feed(frame)
                except Exception as e:
                    logger.debug(f"Failed to send camera feed to web: {e}")

            # Automatic frame capture (every 3 seconds)
            if auto_capture_enabled and (now - last_auto_capture_time >= auto_capture_interval):
                try:
                    save_frame_for_processing(frame, processor, save_files=True, is_auto=True)
                    last_auto_capture_time = now
                except Exception as e:
                    logger.error(f"Auto-capture error: {e}")
            
            # Process on interval
            if now - last_process_time >= processing_interval:
                try:
                    results = processor.process_frame(
                        frame,
                        save_files=False,
                        detection_method=selected_method,
                        confidence_threshold=conf_threshold,
                        force_method_override=force_method_override
                    )
                    last_process_time = now
                    last_results = results
                    status = "SUCCESS" if results['success'] else "FAILED"
                    logger.info(f"Processing result: {status} (time: {results.get('processing_time', 0):.3f}s)")
                    if results.get('detection_method'):
                        logger.info(f"Detection method: {results['detection_method']}")
                    
                    # Send detection results to web interface (if enabled)
                    if WEB_INTEGRATION_ENABLED and results['success']:
                        try:
                            # Send detected pieces
                            pieces_data = []
                            for label, bbox, conf in results.get('detected_pieces', []):
                                pieces_data.append({
                                    'label': label,
                                    'confidence': float(conf),
                                    'bbox': [float(x) for x in bbox]
                                })
                            vision_bridge.save_detected_pieces(pieces_data)
                            
                            # Send board corners
                            if results.get('corners') is not None:
                                corners_list = results['corners'].tolist() if hasattr(results['corners'], 'tolist') else results['corners']
                                vision_bridge.save_board_corners(corners_list)
                        except Exception as e:
                            logger.debug(f"Failed to send detection data to web: {e}")
                except Exception as e:
                    logger.error(f"Processing error: {e}")
                    last_results = {
                        'success': False,
                        'error_message': str(e)[:50],
                        'corners': None,
                        'warped_board': None,
                        'detected_pieces': [],
                        'piece_fen': None,
                        'processing_time': 0
                    }

            # Compose display
            if multi_panel:
                display_image = create_multi_panel_display(
                    frame, last_results, processor.detector, processor.transformer,
                    show_corners, show_pieces,
                    processing_interval, last_process_time,
                    fps=fps,
                    ui_method=selected_method,
                    ui_conf=conf_threshold,
                    calibration_system=processor.calibration_system,
                    auto_capture_enabled=auto_capture_enabled,
                    auto_capture_interval=auto_capture_interval,
                    last_auto_capture_time=last_auto_capture_time
                )
                window_name = 'Live Chess Detection - Multi Panel View'
            else:
                display_frame = frame.copy()
                if last_results['success']:
                    if show_corners and last_results['corners']:
                        display_frame = processor.detector.visualize_corners(display_frame, last_results['corners'])
                    if show_pieces and last_results['detected_pieces']:
                        for label, bbox, conf in last_results['detected_pieces']:
                            x1, y1, x2, y2 = [int(c) for c in bbox]
                            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                            cv2.putText(display_frame, f"{label}: {conf:.2f}", (x1, max(20, y1-10)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    if last_results.get('piece_fen'):
                        fen_text = last_results['piece_fen'][:60] + ("..." if len(last_results['piece_fen']) > 60 else "")
                        cv2.putText(display_frame, f"FEN: {fen_text}", (10, 35),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                else:
                    cv2.putText(display_frame, f"Detection failed: {last_results['error_message']}", (10, 35),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, display_frame.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                display_image = display_frame
                window_name = 'Live Chess Detection'

            # Show
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            # make window size follow image size for readability
            H, W = display_image.shape[:2]
            cv2.resizeWindow(window_name, min(W, 1920), min(H, 1200))
            cv2.imshow(window_name, display_image)
            
            # Force window to stay on top and visible (Linux fix)
            try:
                import platform
                if platform.system() == "Linux":
                    # On Linux, ensure window stays visible
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 0)
            except Exception:
                pass

            # Keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # q or ESC
                break
            elif key == ord('s'):
                # Manual frame capture - save current frame bundle and send data to gameplay.py
                save_frame_for_processing(frame, processor, save_files=True, is_auto=False)
            elif key == ord('a'):
                # Toggle automatic frame capture
                auto_capture_enabled = not auto_capture_enabled
                status = "ENABLED" if auto_capture_enabled else "DISABLED"
                print(f"[AUTO-CAPTURE] {status} - capturing every {auto_capture_interval} seconds")
                if auto_capture_enabled:
                    last_auto_capture_time = now  # Reset timer
            elif key == ord('c'):
                show_corners = not show_corners
                print(f"Corner visualization: {'ON' if show_corners else 'OFF'}")
            elif key == ord('p'):
                show_pieces = not show_pieces
                print(f"Piece overlay: {'ON' if show_pieces else 'OFF'}")
            elif key == ord('m'):
                # cycle through concrete methods; if starting from auto, pick first
                if selected_method == "auto":
                    method_idx = 0
                    selected_method = methods[method_idx]
                else:
                    method_idx = (method_idx + 1) % len(methods)
                    selected_method = methods[method_idx]
                force_method_override = True  # Force using selected method
                print(f"Method: {selected_method} (forced)")
            elif key == ord('o'):
                selected_method = "auto"
                force_method_override = True  # Force using selected method
                print("Method: auto (forced)")
            elif key == ord('r'):
                print("Recalibrating...")
                success = processor.calibration_system.run_full_calibration(camera_id)
                if success:
                    print("Recalibration successful!")
                    # Reload calibration data properly
                    processor.calibration_system.load_calibration_data()
                    # Force using saved calibration
                    force_method_override = False
                    selected_method = "auto"
                else:
                    print("Recalibration failed!")
            elif key == ord('k'):
                print("Starting corner mapping...")
                # Capture current frame for corner mapping
                ret, frame = cap.read()
                if ret:
                    success = processor.calibration_system.select_board_corners_interactive_from_frame(frame)
                    if success:
                        # Update the transformer with new corners and homography
                        processor.transformer.homography_matrix = processor.calibration_system.homography_matrix
                        processor.transformer.inverse_homography_matrix = processor.calibration_system.inverse_homography_matrix
                        processor.transformer.has_homography = True
                        processor.transformer.is_calibrated = True
                        processor.transformer.last_corners = processor.calibration_system.board_corners
                        
                        # Update the detector with new corners
                        processor.detector.last_corners = processor.calibration_system.board_corners
                        
                        # The calibration system data is already updated by the corner mapping function
                        
                        # Force using saved calibration
                        force_method_override = False
                        selected_method = "auto"
                        print("Corner mapping successful! Using new corners for detection")
                        print(f"New corners: {processor.calibration_system.board_corners}")
                    else:
                        print("Corner mapping cancelled or failed!")
                else:
                    print("Failed to capture frame for corner mapping!")
            elif key == ord('['):
                conf_threshold = max(0.15, conf_threshold - 0.01)
                print(f"YOLO confidence: {conf_threshold:.2f}")
            elif key == ord(']'):
                conf_threshold = min(0.35, conf_threshold + 0.01)
                print(f"YOLO confidence: {conf_threshold:.2f}")
            elif key == ord('u'):
                force_method_override = False
                print("Using saved calibration (override disabled)")
            elif key == ord('g'):
                # Stop current game
                if processor.game_active:
                    processor.stop_game()
                    print("Chess game stopped and saved!")
                else:
                    print("No active game to stop")

            time.sleep(0.005)

            if frame_count % 100 == 0:
                gc.collect()

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\nLive detection stopped.")


def run_automatic_capture(camera_id=0, duration_minutes=5):
    """Run automatic image capture with processing."""
    print("\n" + "="*60)
    print("    AUTOMATIC IMAGE CAPTURE")
    print("="*60)
    print(f"Starting automatic capture for {duration_minutes} minutes...")
    print("Images will be captured and processed every 5 seconds")
    print("Press 'q' to quit early")
    print()

    cap = initialize_camera(camera_id)
    if cap is None:
        return

    yolo_weights = find_yolo_weights()
    yolo_model = None
    if yolo_weights:
        try:
            from ultralytics import YOLO
            yolo_model = YOLO(yolo_weights)
            logger.info("YOLO model loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load YOLO model: {e}")

    processor = FrameProcessor(yolo_model)

    # Calibration is handled by FrameProcessor's EnhancedCalibrationSystem
    # Calibration system handles loading automatically

    start_time = time.time()
    end_time = start_time + (duration_minutes * 60)
    capture_interval = 5  # seconds
    last_capture_time = 0
    frame_count = 0

    try:
        while time.time() < end_time:
            ret, frame = cap.read()
            if not ret:
                logger.error("Failed to read frame from camera")
                break

            current_time = time.time()
            if current_time - last_capture_time >= capture_interval:
                frame_count += 1
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")  # Include microseconds for uniqueness
                output_dir = Path(__file__).parent / "test_results" / "automatic_capture" / f"frame_{frame_count:03d}_{timestamp}"

                results = processor.process_frame(
                    frame, output_dir, save_files=True,
                    detection_method="auto",
                    confidence_threshold=0.25
                )

                if results['success']:
                    pieces_count = len(results['detected_pieces'])
                    print(f"  Frame {frame_count}: SUCCESS - {pieces_count} pieces")
                    if results.get('detection_method'):
                        print(f"    Method: {results['detection_method']}")
                else:
                    print(f"  Frame {frame_count}: FAILED - {results['error_message']}")

                last_capture_time = current_time
                elapsed = current_time - start_time
                remaining = end_time - current_time
                print(f"    Progress: {elapsed/60:.1f}min elapsed, {remaining/60:.1f}min remaining")

            display_frame = frame.copy()
            next_capture = max(0, capture_interval - (current_time - last_capture_time))
            cv2.putText(display_frame, f"Frame: {frame_count}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(display_frame, f"Next capture in: {next_capture:.1f}s", (10, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

            cv2.namedWindow('Automatic Capture', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('Automatic Capture', 1440, 1080)
            cv2.imshow('Automatic Capture', display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nEarly termination requested by user")
                break

        print(f"\nAutomatic capture completed!")
        print(f"Total frames captured: {frame_count}")
        print(f"Results saved to: test_results/automatic_capture/")

    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_static_image_processing():
    """Process static test images."""
    print("\n" + "="*60)
    print("    STATIC IMAGE PROCESSING")
    print("="*60)

    test_images = [
        "data/yolo_datasets/our_custom_dataset/IMG_7180.JPG",
        "data/yolo_datasets/our_custom_dataset/IMG_7178.JPG",
        "data/yolo_datasets/our_custom_dataset/IMG_7179.JPG",
        "data/yolo_datasets/our_custom_dataset/IMG_7312.JPG"
    ]

    yolo_weights = find_yolo_weights()
    yolo_model = None
    if yolo_weights:
        try:
            from ultralytics import YOLO
            yolo_model = YOLO(yolo_weights)
            logger.info("YOLO model loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load YOLO model: {e}")

    processor = FrameProcessor(yolo_model)

    print(f"Processing {len(test_images)} test images...\n")
    successful_detections = 0

    for i, image_path in enumerate(test_images, 1):
        full_path = str(Path(__file__).parent / image_path)
        if not Path(full_path).exists():
            logger.warning(f"Image not found: {full_path}")
            continue

        print(f"Processing image {i}/{len(test_images)}: {Path(image_path).name}")

        image = cv2.imread(full_path)
        if image is None:
            logger.error(f"Failed to load image: {full_path}")
            continue

        output_dir = Path(__file__).parent / "test_results" / "run_output" / f"image_{i}"

        results = processor.process_frame(
            image, output_dir, save_files=True,
            detection_method="auto",
            confidence_threshold=0.25
        )

        if results['success']:
            successful_detections += 1
            pieces_count = len(results['detected_pieces'])
            print(f"  SUCCESS - {pieces_count} pieces detected")
            if results.get('detection_method'):
                print(f"  Method: {results['detection_method']}")
            print(f"  Output saved to: {output_dir}")
        else:
            print(f"  FAILED - {results['error_message']}")

    print(f"\nProcessing complete!")
    print(f"Successful detections: {successful_detections}/{len(test_images)}")
    print(f"Results saved to: test_results/run_output/")


def calibrate_camera(camera_id=0, num_images=20):
    """Run camera calibration."""
    import os
    import platform
    
    if platform.system() == "Linux":
        os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
    
    print("\n" + "="*60)
    print("    CAMERA CALIBRATION")
    print("="*60)
    print(f"Starting camera calibration with {num_images} images...")
    print("Press SPACE to capture, 'q' to quit\n")

    cap = initialize_camera(camera_id)
    if cap is None:
        return

    detector = EnhancedChessBoardDetector()

    patterns = [(7, 7), (6, 6), (5, 5), (8, 8), (9, 9)]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    objpoints = []
    imgpoints = []
    successful_pattern = None
    captured_count = 0

    try:
        while captured_count < num_images:
            ret, frame = cap.read()
            if not ret:
                logger.error("Failed to read frame from camera")
                break

            corners = detector.detect_board_corners(frame, method='auto')

            display_frame = frame.copy()
            cv2.putText(display_frame, f"Captured: {captured_count}/{num_images}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            if corners and len(corners) == 4:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                best_pattern = None
                best_corners = None

                for pattern_size in patterns:
                    ret_corners, chess_corners = cv2.findChessboardCorners(
                        gray, pattern_size,
                        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
                    )
                    if ret_corners:
                        best_pattern = pattern_size
                        best_corners = chess_corners
                        break

                if best_pattern:
                    cv2.putText(display_frame, f"Pattern: {best_pattern[0]}x{best_pattern[1]}", (10, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                    cv2.putText(display_frame, "Chessboard detected! Press SPACE to capture", (10, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                    corners2 = cv2.cornerSubPix(gray, best_corners, (11, 11), (-1, -1), criteria)
                    cv2.drawChessboardCorners(display_frame, best_pattern, corners2, True)

                    if successful_pattern is None:
                        successful_pattern = best_pattern
                        objp = np.zeros((best_pattern[0] * best_pattern[1], 3), np.float32)
                        objp[:, :2] = np.mgrid[0:best_pattern[0], 0:best_pattern[1]].T.reshape(-1, 2)
                else:
                    cv2.putText(display_frame, "Board detected but no pattern found", (10, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            else:
                cv2.putText(display_frame, "No chessboard detected", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.namedWindow('Camera Calibration', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('Camera Calibration', 1920, 1440)
            cv2.imshow('Camera Calibration', display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # Space
                if corners and len(corners) == 4 and best_pattern:
                    objpoints.append(objp)
                    imgpoints.append(best_corners)
                    captured_count += 1
                    print(f"Captured image {captured_count}/{num_images}")
                else:
                    print("No chessboard pattern detected in current frame!")
            elif key == ord('q'):
                print("Calibration cancelled by user")
                break

        if captured_count < 10:
            print(f"Not enough images captured ({captured_count}). Need at least 10.")
            return None

        print(f"Calibrating camera with {captured_count} images...")

        ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            objpoints, imgpoints, gray.shape[::-1], None, None
        )

        if ret:
            total_error = 0
            for i in range(len(objpoints)):
                imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
                error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
                total_error += error
            mean_error = total_error / len(objpoints)

            print("Calibration successful!")
            print(f"Mean reprojection error: {mean_error:.3f} pixels")

            calibration_data = {
                'camera_matrix': camera_matrix,
                'dist_coeffs': dist_coeffs,
                'mean_error': mean_error,
                'num_images': captured_count,
                'pattern_size': successful_pattern,
                'timestamp': datetime.now().isoformat()
            }

            calibration_dir = Path(__file__).parent / "test_results" / "camera_calibration"
            calibration_dir.mkdir(parents=True, exist_ok=True)
            calibration_file = calibration_dir / f"calibration_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
            np.savez(str(calibration_file), **calibration_data)
            print(f"Calibration data saved to: {calibration_file}")
            return calibration_data
        else:
            print("Calibration failed!")
            return None

    finally:
        cap.release()
        cv2.destroyAllWindows()


def interactive_camera_selection():
    """Interactive camera selection."""
    print("\n" + "="*60)
    print("    CAMERA SELECTION")
    print("="*60)

    available_cameras = enumerate_available_cameras()
    if not available_cameras:
        print("No cameras detected. Using default camera 0.")
        return 0

    print("\nAvailable cameras:")
    for i, (camera_id, is_available, camera_name) in enumerate(available_cameras, 1):
        status = "Available" if is_available else "Unavailable"
        print(f"{i}. {camera_name} - {status}")

    try:
        choice = int(input(f"Select camera option (1-{len(available_cameras)}): ").strip())
        if 1 <= choice <= len(available_cameras):
            selected_camera = available_cameras[choice - 1]
            camera_id, is_available, camera_name = selected_camera
            if is_available:
                print(f"Selected: {camera_name}")
                return camera_id
            else:
                print("Selected camera is not available, using default (0)")
                return 0
        else:
            print("Invalid choice, using default camera")
            return 0
    except ValueError:
        print("Invalid input, using default camera")
        return 0


def run_corner_mapping_live(frame, calibration_system):
    """
    Run corner mapping during live detection.
    
    Args:
        frame: Current camera frame
        calibration_system: Calibration system instance
        
    Returns:
        bool: True if corner mapping was successful
    """
    print("\n" + "="*60)
    print("    CORNER MAPPING - LIVE DETECTION")
    print("="*60)
    print("Instructions:")
    print("1. Click on the four corners of the chessboard in this order:")
    print("   - Top-Left corner")
    print("   - Top-Right corner") 
    print("   - Bottom-Right corner")
    print("   - Bottom-Left corner")
    print("2. Press ENTER to confirm the corners")
    print("3. Press ESC to cancel")
    print("="*60)
    
    try:
        success = calibration_system.select_board_corners_interactive(frame)
        if success:
            print("\n[SUCCESS] Corner mapping completed!")
            print(f"New corners: {calibration_system.board_corners}")
            
            # Save the calibration data
            calibration_system.save_calibration_data()
            print("Corner mapping saved to calibration files.")
            return True
        else:
            print("\n[INFO] Corner mapping cancelled.")
            return False
            
    except Exception as e:
        print(f"\n[ERROR] Corner mapping failed: {e}")
        return False


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(
        description='Chess Vision Detection Runner',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --live
  python run.py --static
  python run.py --auto --duration 10
  python run.py --calibrate
  python run.py --live --camera 1
  python run.py --live --camera 1
        """
    )

    # Modes
    parser.add_argument('--live', action='store_true', help='Run live camera detection')
    parser.add_argument('--static', action='store_true', help='Run static image processing')
    parser.add_argument('--auto', action='store_true', help='Run automatic image capture')
    parser.add_argument('--calibrate', action='store_true', help='Run camera calibration')

    # Camera options
    parser.add_argument('--camera', type=int, default=0, help='Camera device ID (default: 0)')

    # Options
    parser.add_argument('--duration', type=int, default=5, help='Duration in minutes for automatic capture (default: 5)')
    parser.add_argument('--cal-images', type=int, default=20, help='Number of images for calibration (default: 20)')
    parser.add_argument('--verbose', '-v', action='store_true', help='Enable verbose logging')

    args = parser.parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    print("="*80)
    print("    CHESS VISION DETECTION RUNNER - FIXED (updated)")
    print("    Board Detection + YOLO Pieces + FEN Generation")
    print("="*80)

    try:
        if args.calibrate:
            calibrate_camera(args.camera, args.cal_images)
        elif args.auto:
            run_automatic_capture(args.camera, args.duration)
        elif args.live:
            # Force calibration before live detection
            print("\n" + "="*60)
            print("    CALIBRATION REQUIRED FOR LIVE DETECTION")
            print("="*60)
            print("Live detection requires calibration for stable board detection.")
            print("This ensures consistent corner detection without fluctuation.")
            
            # Check if calibration already exists
            from vision.enhanced_calibration_system import EnhancedCalibrationSystem
            calibration_system = EnhancedCalibrationSystem()
            has_calibration = calibration_system.load_calibration_data()
            
            if has_calibration:
                print(f"\n[SUCCESS] Existing calibration found!")
                print(f"Board corners: {calibration_system.board_corners}")
                print(f"Camera calibration error: {calibration_system.calibration_error:.3f}px")
                print("Using existing calibration for live detection.")
            else:
                print("\n[ERROR] No calibration data found.")
                print("Calibration is required for live detection.")
                
                response = input("Do you want to calibrate now? (y/n): ").strip().lower()
                if response == 'y':
                    print("Starting calibration...")
                    success = calibration_system.run_full_calibration(args.camera)
                    if not success:
                        print("Calibration failed. Exiting.")
                        sys.exit(1)
                    print("Calibration completed successfully!")
                else:
                    print("Calibration is required for live detection. Exiting.")
                    sys.exit(1)
            
            # Now start live detection
            print("\n" + "="*60)
            print("    STARTING LIVE DETECTION")
            print("="*60)
            run_live_camera_detection(args.camera)
        elif args.static:
            run_static_image_processing()
        else:
            # Interactive menu
            print("\nChoose detection mode:")
            print("1. Live camera detection (real-time)")
            print("2. Static image processing (test images)")
            print("3. Automatic image capture (every 5 seconds)")
            print("4. Camera calibration\n")

            choice = input("Select mode (1-4): ").strip()

            if choice == "1":
                camera_id = interactive_camera_selection()
                
                # Force calibration before live detection
                print("\n" + "="*60)
                print("    CALIBRATION REQUIRED FOR LIVE DETECTION")
                print("="*60)
                print("Live detection requires calibration for stable board detection.")
                print("This ensures consistent corner detection without fluctuation.")
                
                # Check if calibration already exists
                from vision.enhanced_calibration_system import EnhancedCalibrationSystem
                calibration_system = EnhancedCalibrationSystem()
                has_calibration = calibration_system.load_calibration_data()
                
                if has_calibration:
                    print(f"\n[SUCCESS] Existing calibration found!")
                    print(f"Board corners: {calibration_system.board_corners}")
                    print(f"Camera calibration error: {calibration_system.calibration_error:.3f}px")
                    
                    response = input("\nDo you want to use existing calibration or recalibrate? (u/r): ").strip().lower()
                    if response == 'r':
                        print("Starting recalibration...")
                        success = calibration_system.run_full_calibration(camera_id)
                        if not success:
                            print("Recalibration failed. Exiting.")
                            sys.exit(1)
                        print("Recalibration completed successfully!")
                    else:
                        print("Using existing calibration.")
                else:
                    print("\n[ERROR] No calibration data found.")
                    print("Calibration is required for live detection.")
                    
                    response = input("Do you want to calibrate now? (y/n): ").strip().lower()
                    if response == 'y':
                        print("Starting calibration...")
                        success = calibration_system.run_full_calibration(camera_id)
                        if not success:
                            print("Calibration failed. Exiting.")
                            sys.exit(1)
                        print("Calibration completed successfully!")
                    else:
                        print("Calibration is required for live detection. Exiting.")
                        sys.exit(1)
                
                # Now start live detection
                print("\n" + "="*60)
                print("    STARTING LIVE DETECTION")
                print("="*60)
                run_live_camera_detection(camera_id)
            elif choice == "2":
                run_static_image_processing()
            elif choice == "3":
                camera_id = interactive_camera_selection()
                try:
                    duration = int(input("Enter duration in minutes (default 5): ").strip() or "5")
                except ValueError:
                    duration = 5
                run_automatic_capture(camera_id, duration)
            elif choice == "4":
                camera_id = interactive_camera_selection()
                
                # Use EnhancedCalibrationSystem for proper calibration with manual corner selection
                from vision.enhanced_calibration_system import EnhancedCalibrationSystem
                calibration_system = EnhancedCalibrationSystem()
                
                print("\n" + "="*60)
                print("    ENHANCED CAMERA CALIBRATION")
                print("="*60)
                print("This will calibrate the camera and allow you to manually select board corners.")
                print("The manual corner selection ensures accurate board detection.")
                print()
                
                success = calibration_system.run_full_calibration(camera_id)
                if success:
                    print("\n[SUCCESS] Calibration completed successfully!")
                    print("You can now use live detection with accurate board detection.")
                else:
                    print("\n[ERROR] Calibration failed. Please try again.")
            else:
                print("Invalid choice. Exiting.")
                sys.exit(1)

    except KeyboardInterrupt:
        print("\nInterrupted by user. Goodbye!")
    except Exception as e:
        logger.error(f"Error: {e}")
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()