#!/usr/bin/env python3
"""
Live Chess Board Detection using Enhanced Vision Pipeline
Real-time camera feed with chess board detection and visualization.
"""

import cv2
import numpy as np
import logging
import time
import sys
import os
from pathlib import Path

# Add src to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision.enhanced_chessboard_detector import EnhancedChessBoardDetector
from vision.enhanced_homography_transformer import EnhancedHomographyTransformer
from vision.enhanced_calibration_system import EnhancedCalibrationSystem

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def enumerate_available_cameras(max_cameras=10):
    """
    Enumerate available cameras and test their availability.
    
    Args:
        max_cameras: Maximum number of camera indices to test
        
    Returns:
        List of tuples (camera_id, is_available, camera_name)
    """
    available_cameras = []
    
    print("Scanning for available cameras...")
    
    for camera_id in range(max_cameras):
        try:
            from vision.camera_utils import initialize_camera_robust
            cap = initialize_camera_robust(camera_id)
        except ImportError:
            cap = cv2.VideoCapture(camera_id)
        
        if cap is not None and cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                
                camera_name = f"Camera {camera_id} ({width}x{height} @ {fps:.1f}fps)"
                available_cameras.append((camera_id, True, camera_name))
                logger.info(f"Found available camera: {camera_name}")
            else:
                logger.warning(f"Camera {camera_id} opened but failed to read frame")
            cap.release()
        else:
            logger.debug(f"Camera {camera_id} not available")
            if cap is not None:
                cap.release()
    
    if not available_cameras:
        logger.warning("No cameras found")
        print("No cameras detected. Make sure your camera is connected and not being used by another application.")
    
    return available_cameras


class LiveChessDetector:
    """Live chess board detection with real-time visualization."""
    
    def __init__(self, camera_id=0, output_size=800, processing_interval=2.5, multi_panel=True):
        """
        Initialize live chess detector.
        
        Args:
            camera_id: Camera device ID (default: 0)
            output_size: Size for bird's eye view output
            droidcam_ip: DroidCam IP address (e.g., "192.168.1.100:4747")
            processing_interval: Time interval in seconds between processing frames
            multi_panel: Whether to use multi-panel display (default: True)
        """
        self.camera_id = camera_id
        self.output_size = output_size
        self.processing_interval = processing_interval
        self.multi_panel = multi_panel
        
        # Initialize detectors
        self.detector = EnhancedChessBoardDetector()
        self.transformer = EnhancedHomographyTransformer(output_size)
        self.calibration_system = EnhancedCalibrationSystem(output_size)
        
        # Detection state
        self.last_corners = None
        self.last_homography = None
        self.is_calibrated = False
        self.calibration_frames = 0
        self.max_calibration_frames = 5  # Recalibrate every N frames
        
        # Load existing calibration data
        self._load_calibration_data()
        
        # Visualization settings
        self.show_corners = True
        self.show_grid = True
        self.show_diagonals = True
        self.show_birdseye = True
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # Processing control
        self.last_process_time = 0
        self.last_results = {
            'corners_detected': False,
            'homography_valid': False,
            'birdseye_view': None,
            'visualization': None
        }
    
    def _load_calibration_data(self):
        """Load existing calibration data."""
        if self.calibration_system.load_calibration_data():
            # Apply calibration data to transformer
            if self.calibration_system.board_corners:
                # Set the corners directly without requiring an image
                self.last_corners = self.calibration_system.board_corners
                self.is_calibrated = True
                
                # Apply camera calibration to transformer if available
                if (self.calibration_system.camera_matrix is not None and 
                    self.calibration_system.dist_coeffs is not None):
                    self.transformer.camera_matrix = self.calibration_system.camera_matrix
                    self.transformer.dist_coeffs = self.calibration_system.dist_coeffs
                    logger.info("Applied camera calibration data to transformer")
                
                logger.info("Loaded existing calibration data")
                logger.info(f"Board corners: {self.calibration_system.board_corners}")
            else:
                logger.info("No board corners found in calibration data")
        else:
            logger.info("No existing calibration data found")
    
    def run_calibration(self):
        """Run the calibration process."""
        print("\n" + "="*60)
        print("    CALIBRATION REQUIRED")
        print("="*60)
        print("No calibration data found. Running calibration process...")
        
        success = self.calibration_system.run_full_calibration(self.camera_id)
        if success:
            # Reload calibration data
            self._load_calibration_data()
            print("Calibration completed successfully!")
            return True
        else:
            print("Calibration failed!")
            return False
        
    def initialize_camera(self):
        """Initialize camera capture."""
        from vision.camera_utils import initialize_camera_robust
        
        self.cap = initialize_camera_robust(self.camera_id)
        if self.cap is None:
            raise RuntimeError(f"Failed to open camera {self.camera_id}")
        
        logger.info(f"Camera {self.camera_id} initialized successfully")
        
    def detect_and_visualize(self, frame):
        """
        Detect chess board and create visualizations.
        
        Args:
            frame: Input camera frame
            
        Returns:
            Dictionary with visualization results
        """
        results = {
            'corners_detected': False,
            'homography_valid': False,
            'birdseye_view': None,
            'visualization': frame.copy()
        }
        
        # Use stored corners if available, otherwise detect
        if self.last_corners and self.is_calibrated:
            corners = self.last_corners
            logger.info("Using saved calibration corners")
        else:
            logger.info("No saved calibration found, running auto-detection...")
            corners = self.detector.detect_board_corners(frame, 'auto')
        
        if len(corners) == 4:
            results['corners_detected'] = True
            self.last_corners = corners
            
            # Visualize corners
            if self.show_corners:
                results['visualization'] = self.detector.visualize_corners(
                    results['visualization'], corners
                )
            
            # Calibrate homography if needed (only if not already calibrated with saved data)
            if not self.is_calibrated or self.calibration_frames >= self.max_calibration_frames:
                success = self.transformer.calibrate(frame, corners)
                if success:
                    self.is_calibrated = True
                    self.calibration_frames = 0
                    logger.info("Homography recalibrated successfully")
                else:
                    logger.warning("Homography calibration failed")
            else:
                logger.info("Using existing homography calibration")
            
            # Generate bird's eye view if calibrated
            if self.is_calibrated:
                results['homography_valid'] = True
                
                # Generate bird's eye view
                if self.show_birdseye:
                    birdseye = self.transformer.transform_to_birdseye(frame)
                    if birdseye is not None:
                        results['birdseye_view'] = birdseye
                        
                        # Add grid overlay
                        if self.show_grid:
                            results['birdseye_view'] = self.transformer.draw_precise_grid(
                                results['birdseye_view']
                            )
                
                # Add diagonal mapping to main visualization
                if self.show_diagonals:
                    results['visualization'] = self._add_diagonal_mapping(
                        results['visualization']
                    )
            
            self.calibration_frames += 1
        
        return results
    
    def _add_diagonal_mapping(self, image):
        """Add diagonal square mapping to the image."""
        if not self.is_calibrated:
            return image
        
        vis_image = image.copy()
        
        try:
            for row in range(8):
                for col in range(8):
                    # Get square corners
                    corners = self.transformer.get_square_coordinates(row, col)
                    if len(corners) == 4:
                        # Draw diagonal lines
                        cv2.line(vis_image, 
                                (int(corners[0][0]), int(corners[0][1])), 
                                (int(corners[3][0]), int(corners[3][1])), 
                                (0, 255, 0), 1)
                        cv2.line(vis_image, 
                                (int(corners[1][0]), int(corners[1][1])), 
                                (int(corners[2][0]), int(corners[2][1])), 
                                (0, 255, 0), 1)
                        
                        # Draw square outline
                        pts = np.array([(int(corners[i][0]), int(corners[i][1])) for i in range(4)], dtype=np.int32)
                        cv2.polylines(vis_image, [pts], True, (255, 0, 0), 1)
        except Exception as e:
            logger.warning(f"Failed to add diagonal mapping: {e}")
        
        return vis_image
    
    def create_multi_panel_display(self, frame, results):
        """Create a comprehensive multi-panel display showing all detection stages."""
        # Panel dimensions
        panel_width = 400
        panel_height = 300
        margin = 10
        
        # Create main display canvas (2x3 grid)
        canvas_width = panel_width * 2 + margin * 3
        canvas_height = panel_height * 3 + margin * 4
        canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
        
        # Panel 1: Original camera feed with corner detection
        panel1 = frame.copy()
        if results['corners_detected'] and self.show_corners and self.last_corners is not None and len(self.last_corners) == 4:
            panel1 = self.detector.visualize_corners(panel1, self.last_corners)
        
        # Add status overlay to panel 1
        cv2.putText(panel1, "1. Original + Corners", (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        status_color = (0, 255, 0) if results['corners_detected'] else (0, 0, 255)
        status_text = "BOARD DETECTED" if results['corners_detected'] else "NO BOARD"
        cv2.putText(panel1, status_text, (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2)
        
        # Resize and place panel 1
        panel1_resized = cv2.resize(panel1, (panel_width, panel_height))
        canvas[margin:margin+panel_height, margin:margin+panel_width] = panel1_resized
        
        # Panel 2: Bird's eye view
        if results['birdseye_view'] is not None:
            panel2 = results['birdseye_view'].copy()
            if self.show_grid:
                panel2 = self.transformer.draw_precise_grid(panel2)
        else:
            panel2 = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
            cv2.putText(panel2, "No Bird's Eye View", (50, panel_height//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)
        
        cv2.putText(panel2, "2. Bird's Eye View", (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        homography_color = (0, 255, 0) if results['homography_valid'] else (0, 165, 255)
        homography_text = "CALIBRATED" if results['homography_valid'] else "CALIBRATING..."
        cv2.putText(panel2, homography_text, (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, homography_color, 2)
        
        # Resize and place panel 2
        panel2_resized = cv2.resize(panel2, (panel_width, panel_height))
        canvas[margin:margin+panel_height, margin*2+panel_width:margin*2+panel_width*2] = panel2_resized
        
        # Panel 3: Piece detection visualization
        panel3 = frame.copy()
        if hasattr(results, 'detected_pieces') and results.get('detected_pieces') and len(results['detected_pieces']) > 0:
            for label, bbox, conf in results['detected_pieces']:
                x1, y1, x2, y2 = [int(coord) for coord in bbox]
                cv2.rectangle(panel3, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(panel3, f"{label}: {conf:.2f}", (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        cv2.putText(panel3, "3. Piece Detection", (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        pieces_count = len(results.get('detected_pieces', []))
        cv2.putText(panel3, f"Pieces: {pieces_count}", (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Resize and place panel 3
        panel3_resized = cv2.resize(panel3, (panel_width, panel_height))
        canvas[margin*2+panel_height:margin*2+panel_height*2, margin:margin+panel_width] = panel3_resized
        
        # Panel 4: FEN and analysis results
        panel4 = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
        cv2.putText(panel4, "4. Analysis Results", (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        y_offset = 60
        # FEN notation
        fen_text = results.get('piece_fen', 'No FEN generated')
        if len(fen_text) > 30:
            fen_text = fen_text[:30] + "..."
        cv2.putText(panel4, f"FEN: {fen_text}", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        y_offset += 25
        
        # Processing status
        processing_status = "PROCESSING" if (time.time() - self.last_process_time) < self.processing_interval else "WAITING"
        cv2.putText(panel4, f"Status: {processing_status}", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        y_offset += 25
        
        # FPS
        cv2.putText(panel4, f"FPS: {self.current_fps:.1f}", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        y_offset += 25
        
        # Processing interval
        cv2.putText(panel4, f"Interval: {self.processing_interval}s", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        y_offset += 25
        
        # Calibration status
        calibration_status = "CALIBRATED" if self.is_calibrated else "NOT CALIBRATED"
        calibration_color = (0, 255, 0) if self.is_calibrated else (0, 0, 255)
        cv2.putText(panel4, f"Calibration: {calibration_status}", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, calibration_color, 1)
        
        # Resize and place panel 4
        panel4_resized = cv2.resize(panel4, (panel_width, panel_height))
        canvas[margin*2+panel_height:margin*2+panel_height*2, margin*2+panel_width:margin*2+panel_width*2] = panel4_resized
        
        # Panel 5: Diagonal mapping
        panel5 = frame.copy()
        if results['homography_valid'] and self.show_diagonals:
            panel5 = self._add_diagonal_mapping(panel5)
        
        cv2.putText(panel5, "5. Square Mapping", (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        mapping_status = "ACTIVE" if (results['homography_valid'] and self.show_diagonals) else "INACTIVE"
        cv2.putText(panel5, f"Mapping: {mapping_status}", (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Resize and place panel 5
        panel5_resized = cv2.resize(panel5, (panel_width, panel_height))
        canvas[margin*3+panel_height*2:margin*3+panel_height*3, margin:margin+panel_width] = panel5_resized
        
        # Panel 6: Controls and info
        panel6 = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
        cv2.putText(panel6, "6. Controls & Info", (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        controls = [
            "q - Quit",
            "s - Save frame", 
            "c - Toggle corners",
            "g - Toggle grid",
            "d - Toggle diagonals",
            "b - Toggle birdseye",
            "r - Recalibrate"
        ]
        
        y_offset = 60
        for control in controls:
            cv2.putText(panel6, control, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y_offset += 20
        
        # Resize and place panel 6
        panel6_resized = cv2.resize(panel6, (panel_width, panel_height))
        canvas[margin*3+panel_height*2:margin*3+panel_height*3, margin*2+panel_width:margin*2+panel_width*2] = panel6_resized
        
        return canvas
    
    def update_fps(self):
        """Update FPS counter."""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def add_info_overlay(self, image, results):
        """Add information overlay to the image."""
        # FPS
        cv2.putText(image, f"FPS: {self.current_fps:.1f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Detection status
        status_color = (0, 255, 0) if results['corners_detected'] else (0, 0, 255)
        status_text = "BOARD DETECTED" if results['corners_detected'] else "NO BOARD"
        cv2.putText(image, status_text, (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        # Homography status
        if results['corners_detected']:
            homography_color = (0, 255, 0) if results['homography_valid'] else (0, 165, 255)
            homography_text = "CALIBRATED" if results['homography_valid'] else "CALIBRATING..."
            cv2.putText(image, homography_text, (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, homography_color, 2)
        
        # Controls
        cv2.putText(image, "Press 'q' to quit, 's' to save, 'c' to toggle corners", 
                   (10, image.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def run(self):
        """Run live detection loop."""
        try:
            self.initialize_camera()
            
            # Check if calibration is needed
            if not self.is_calibrated:
                print("\n" + "="*60)
                print("    CALIBRATION CHECK")
                print("="*60)
                response = input("No calibration data found. Do you want to calibrate now? (y/n): ").strip().lower()
                if response == 'y':
                    if not self.run_calibration():
                        print("Calibration failed. Exiting.")
                        return
                else:
                    print("Proceeding without calibration. Detection may be less accurate.")
            
            logger.info("Starting live chess detection...")
            logger.info(f"Processing frames every {self.processing_interval} seconds to optimize performance")
            logger.info("Controls:")
            logger.info("  'q' - Quit")
            logger.info("  's' - Save current frame")
            logger.info("  'c' - Toggle corner visualization")
            logger.info("  'g' - Toggle grid overlay")
            logger.info("  'd' - Toggle diagonal mapping")
            logger.info("  'b' - Toggle bird's eye view")
            logger.info("  'r' - Recalibrate")
            
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    logger.error("Failed to read frame from camera")
                    break
                
                # Process frame based on time interval to reduce CPU load
                current_time = time.time()
                if current_time - self.last_process_time >= self.processing_interval:
                    # Detect and visualize
                    results = self.detect_and_visualize(frame)
                    self.last_process_time = current_time
                    self.last_results = results
                else:
                    # Use last results for visualization
                    results = self.last_results.copy()
                    if results['visualization'] is not None:
                        # Update visualization with current frame but keep detection results
                        results['visualization'] = frame.copy()
                        # Re-apply visualizations from last detection
                        if results['corners_detected'] and self.show_corners and self.last_corners is not None:
                            results['visualization'] = self.detector.visualize_corners(
                                results['visualization'], self.last_corners
                            )
                        if results['homography_valid'] and self.show_diagonals:
                            results['visualization'] = self._add_diagonal_mapping(results['visualization'])
                
                # Update FPS
                self.update_fps()
                
                if self.multi_panel:
                    # Create multi-panel display
                    display_image = self.create_multi_panel_display(frame, results)
                    window_name = 'Live Chess Detection - Multi Panel View'
                else:
                    # Use single panel display
                    self.add_info_overlay(results['visualization'], results)
                    display_image = results['visualization']
                    window_name = 'Live Chess Detection'
                
                # Display the chosen view
                cv2.imshow(window_name, display_image)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self._save_current_frame(frame, results)
                elif key == ord('c'):
                    self.show_corners = not self.show_corners
                    logger.info(f"Corner visualization: {'ON' if self.show_corners else 'OFF'}")
                elif key == ord('g'):
                    self.show_grid = not self.show_grid
                    logger.info(f"Grid overlay: {'ON' if self.show_grid else 'OFF'}")
                elif key == ord('d'):
                    self.show_diagonals = not self.show_diagonals
                    logger.info(f"Diagonal mapping: {'ON' if self.show_diagonals else 'OFF'}")
                elif key == ord('b'):
                    self.show_birdseye = not self.show_birdseye
                    logger.info(f"Bird's eye view: {'ON' if self.show_birdseye else 'OFF'}")
                elif key == ord('r'):
                    logger.info("Recalibrating...")
                    if self.run_calibration():
                        logger.info("Recalibration successful!")
                    else:
                        logger.warning("Recalibration failed!")
        
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception as e:
            logger.error(f"Error in live detection: {e}")
        finally:
            self.cleanup()
    
    def _save_current_frame(self, frame, results):
        """Save current frame and results."""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        save_dir = f"test_results/live_detection_{timestamp}"
        os.makedirs(save_dir, exist_ok=True)
        
        # Save original frame
        cv2.imwrite(os.path.join(save_dir, "00_original_frame.jpg"), frame)
        
        # Save visualization
        cv2.imwrite(os.path.join(save_dir, "01_detection_result.jpg"), results['visualization'])
        
        # Save bird's eye view if available
        if results['birdseye_view'] is not None:
            cv2.imwrite(os.path.join(save_dir, "02_birdseye_view.jpg"), results['birdseye_view'])
        
        logger.info(f"Frame saved to {save_dir}")
    
    def cleanup(self):
        """Clean up resources."""
        if hasattr(self, 'cap'):
            self.cap.release()
        cv2.destroyAllWindows()
        logger.info("Cleanup completed")


def main():
    """Main function for live detection."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Live Chess Board Detection')
    parser.add_argument('--camera', type=int, default=0, help='Camera device ID (default: 0)')
    parser.add_argument('--droidcam', type=str, help='DroidCam IP address (e.g., "192.168.1.100" or "192.168.1.100:4747")')
    parser.add_argument('--output-size', type=int, default=800, help='Bird\'s eye view output size (default: 800)')
    parser.add_argument('--processing-interval', type=float, default=2.5, help='Processing interval in seconds (default: 2.5)')
    parser.add_argument('--single-panel', action='store_true', help='Use single panel display instead of multi-panel')
    
    args = parser.parse_args()
    
    # Interactive camera selection if no arguments provided
    if not args.droidcam and args.camera == 0:
        print("\n" + "="*60)
        print("    LIVE CHESS DETECTION - CAMERA SELECTION")
        print("="*60)
        
        # Enumerate available cameras
        available_cameras = enumerate_available_cameras()
        
        if not available_cameras:
            print("No cameras detected. Using default camera 0.")
        else:
            print("\nAvailable cameras:")
            for i, (camera_id, is_available, camera_name) in enumerate(available_cameras, 1):
                status = "Available" if is_available else "Unavailable"
                print(f"{i}. {camera_name} - {status}")
            
            print(f"{len(available_cameras) + 1}. Use DroidCam iPhone camera")
            print(f"{len(available_cameras) + 2}. Manual camera ID input")
            print()
            
            try:
                choice = int(input(f"Select camera option (1-{len(available_cameras) + 2}): ").strip())
                
                if 1 <= choice <= len(available_cameras):
                    # Selected an available camera
                    selected_camera = available_cameras[choice - 1]
                    camera_id, is_available, camera_name = selected_camera
                    if is_available:
                        print(f"Selected: {camera_name}")
                        args.camera = camera_id
                    else:
                        print("Selected camera is not available, using default (0)")
                elif choice == len(available_cameras) + 1:
                    # DroidCam option
                    ip_input = input("Enter DroidCam IP address (e.g., 192.168.1.100:4747): ").strip()
                    if ip_input:
                        args.droidcam = ip_input
                    else:
                        print("No IP address provided, using built-in webcam")
                elif choice == len(available_cameras) + 2:
                    # Manual input
                    try:
                        camera_id = int(input("Enter camera ID (0, 1, 2, etc.): ").strip())
                        args.camera = camera_id
                    except ValueError:
                        print("Invalid camera ID, using default (0)")
                else:
                    print("Invalid choice, using default camera")
                    
            except ValueError:
                print("Invalid input, using default camera")
    
    try:
        detector = LiveChessDetector(
            camera_id=args.camera, 
            output_size=args.output_size,
            droidcam_ip=args.droidcam,
            processing_interval=args.processing_interval,
            multi_panel=not args.single_panel
        )
        detector.run()
    except Exception as e:
        logger.error(f"Failed to start live detection: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
