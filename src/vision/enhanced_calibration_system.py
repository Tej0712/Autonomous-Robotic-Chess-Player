#!/usr/bin/env python3
"""
Enhanced Camera and Board Calibration System
Combines camera calibration with manual board corner selection and persistent storage.
"""

import cv2
import numpy as np
import json
import logging
import time
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from datetime import datetime
import os
import sys

# Add src to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision.enhanced_chessboard_detector import EnhancedChessBoardDetector
from vision.enhanced_homography_transformer import EnhancedHomographyTransformer

logger = logging.getLogger(__name__)


class EnhancedCalibrationSystem:
    """
    Enhanced calibration system that combines camera calibration with manual board corner selection.
    """
    
    def __init__(self, output_size=800):
        """
        Initialize the calibration system.
        
        Args:
            output_size: Size for bird's eye view output
        """
        self.output_size = output_size
        self.detector = EnhancedChessBoardDetector()
        self.transformer = EnhancedHomographyTransformer(output_size)
        
        # Calibration data storage
        self.calibration_dir = Path("config/calibration")
        self.calibration_dir.mkdir(parents=True, exist_ok=True)
        
        # Camera calibration data
        self.camera_matrix = None
        self.dist_coeffs = None
        self.calibration_error = None
        
        # Board corner data
        self.board_corners = None
        self.homography_matrix = None
        self.is_calibrated = False
        
        # Interactive selection state
        self.corners = []
        self.current_corner = 0
        self.corner_names = ['a8 (Top-Left)', 'h8 (Top-Right)', 'h1 (Bottom-Right)', 'a1 (Bottom-Left)']
        self.colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0)]
        self.labels = ['a8', 'h8', 'h1', 'a1']
    
    def load_calibration_data(self) -> bool:
        """
        Load existing calibration data from storage.
        
        Returns:
            True if calibration data was loaded successfully
        """
        try:
            # Load camera calibration
            camera_file = self.calibration_dir / "camera_calibration.json"
            if camera_file.exists():
                with open(camera_file, 'r') as f:
                    camera_data = json.load(f)
                    self.camera_matrix = np.array(camera_data['camera_matrix'])
                    self.dist_coeffs = np.array(camera_data['dist_coeffs'])
                    self.calibration_error = camera_data.get('mean_error', 0.0)
                    logger.info(f"Loaded camera calibration (error: {self.calibration_error:.3f}px)")
            
            # Load board corners
            corners_file = self.calibration_dir / "board_corners.json"
            if corners_file.exists():
                with open(corners_file, 'r') as f:
                    corners_data = json.load(f)
                    self.board_corners = [tuple(corner) for corner in corners_data['corners']]
                    self.homography_matrix = np.array(corners_data.get('homography_matrix', []))
                    self.is_calibrated = corners_data.get('is_calibrated', False)
                    logger.info(f"Loaded board corners: {self.board_corners}")
            
            return self.is_calibrated
            
        except Exception as e:
            logger.error(f"Failed to load calibration data: {e}")
            return False
    
    def save_calibration_data(self) -> bool:
        """
        Save calibration data to storage.
        
        Returns:
            True if data was saved successfully
        """
        try:
            # Save camera calibration
            if self.camera_matrix is not None and self.dist_coeffs is not None:
                camera_data = {
                    'camera_matrix': self.camera_matrix.tolist(),
                    'dist_coeffs': self.dist_coeffs.tolist(),
                    'mean_error': self.calibration_error,
                    'timestamp': datetime.now().isoformat()
                }
                camera_file = self.calibration_dir / "camera_calibration.json"
                with open(camera_file, 'w') as f:
                    json.dump(camera_data, f, indent=2)
                logger.info(f"Saved camera calibration to {camera_file}")
            
            # Save board corners
            if self.board_corners is not None:
                corners_data = {
                    'corners': self.board_corners,
                    'homography_matrix': self.homography_matrix.tolist() if self.homography_matrix is not None else [],
                    'is_calibrated': self.is_calibrated,
                    'timestamp': datetime.now().isoformat()
                }
                corners_file = self.calibration_dir / "board_corners.json"
                with open(corners_file, 'w') as f:
                    json.dump(corners_data, f, indent=2)
                logger.info(f"Saved board corners to {corners_file}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to save calibration data: {e}")
            return False
    
    def calibrate_camera(self, camera_id=0, droidcam_ip=None, num_images=15) -> bool:
        """
        Perform camera calibration using chessboard patterns.
        
        Args:
            camera_id: Camera device ID
            droidcam_ip: DroidCam IP address
            num_images: Number of calibration images to capture
            
        Returns:
            True if calibration was successful
        """
        print("\n" + "="*60)
        print("    CAMERA CALIBRATION")
        print("="*60)
        print(f"Starting camera calibration with {num_images} images...")
        print("Press SPACE to capture, 'q' to quit")
        print("Move the chessboard to different positions and angles\n")
        
        # Initialize camera
        cap = self._initialize_camera(camera_id)
        if cap is None:
            return False
        
        # Calibration parameters
        patterns = [(7, 7), (6, 6), (5, 5), (8, 8), (9, 9)]
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        
        objpoints = []
        imgpoints = []
        captured_count = 0
        
        try:
            while captured_count < num_images:
                ret, frame = cap.read()
                if not ret:
                    logger.error("Failed to read frame from camera")
                    break
                
                # Undistort frame if we have previous calibration
                if self.camera_matrix is not None and self.dist_coeffs is not None:
                    frame = cv2.undistort(frame, self.camera_matrix, self.dist_coeffs)
                
                # Try to detect chessboard pattern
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
                
                # Display frame with status
                display_frame = frame.copy()
                cv2.putText(display_frame, f"Captured: {captured_count}/{num_images}", (10, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                
                if best_corners is not None:
                    # Refine corners
                    refined_corners = cv2.cornerSubPix(
                        gray, best_corners, (11, 11), (-1, -1), criteria
                    )
                    
                    # Draw detected pattern
                    cv2.drawChessboardCorners(display_frame, best_pattern, refined_corners, True)
                    cv2.putText(display_frame, f"Pattern: {best_pattern}", (10, 80),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(display_frame, "Press SPACE to capture", (10, 120),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    
                    # Prepare object points
                    objp = np.zeros((best_pattern[0] * best_pattern[1], 3), np.float32)
                    objp[:, :2] = np.mgrid[0:best_pattern[0], 0:best_pattern[1]].T.reshape(-1, 2)
                else:
                    cv2.putText(display_frame, "No chessboard detected", (10, 80),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(display_frame, "Move chessboard and try again", (10, 120),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Show frame
                cv2.namedWindow('Camera Calibration', cv2.WINDOW_NORMAL)
                cv2.resizeWindow('Camera Calibration', 1280, 720)
                cv2.imshow('Camera Calibration', display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord(' '):  # Space
                    if best_corners is not None:
                        objpoints.append(objp)
                        imgpoints.append(refined_corners)
                        captured_count += 1
                        print(f"Captured image {captured_count}/{num_images}")
                    else:
                        print("No chessboard pattern detected in current frame!")
                elif key == ord('q'):
                    print("Calibration cancelled by user")
                    break
            
            if captured_count < 10:
                print(f"Not enough images captured ({captured_count}). Need at least 10.")
                return False
            
            print(f"Calibrating camera with {captured_count} images...")
            
            # Perform calibration with conservative distortion modeling
            # Use only k1, k2 (radial distortion) and p1, p2 (tangential distortion)
            # This prevents extreme distortion coefficients
            flags = cv2.CALIB_FIX_K3  # Fix k3 to 0 to prevent extreme distortion
            ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
                objpoints, imgpoints, gray.shape[::-1], None, None, flags=flags
            )
            
            if ret:
                # Calculate reprojection error
                total_error = 0
                for i in range(len(objpoints)):
                    imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
                    error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
                    total_error += error
                mean_error = total_error / len(objpoints)
                
                # Validate distortion coefficients are reasonable
                k1, k2, p1, p2, k3 = dist_coeffs[0] if len(dist_coeffs[0]) >= 5 else (0, 0, 0, 0, 0)
                
                # Check if distortion coefficients are within reasonable bounds
                if abs(k1) > 1.0 or abs(k2) > 1.0 or abs(k3) > 1.0:
                    print(f"WARNING: Extreme distortion coefficients detected!")
                    print(f"k1={k1:.3f}, k2={k2:.3f}, k3={k3:.3f}")
                    print("This may cause visual distortion. Consider recalibrating with better conditions.")
                    
                    # Optionally, clamp extreme values
                    dist_coeffs_clamped = dist_coeffs.copy()
                    dist_coeffs_clamped[0][0] = max(-1.0, min(1.0, k1))  # k1
                    dist_coeffs_clamped[0][1] = max(-1.0, min(1.0, k2))  # k2
                    if len(dist_coeffs_clamped[0]) > 4:
                        dist_coeffs_clamped[0][4] = max(-1.0, min(1.0, k3))  # k3
                    
                    print("Using clamped distortion coefficients for better stability.")
                    dist_coeffs = dist_coeffs_clamped
                
                # Store calibration data
                self.camera_matrix = camera_matrix
                self.dist_coeffs = dist_coeffs
                self.calibration_error = mean_error
                
                print("Camera calibration successful!")
                print(f"Mean reprojection error: {mean_error:.3f} pixels")
                print(f"Distortion coefficients: k1={k1:.3f}, k2={k2:.3f}, k3={k3:.3f}")
                
                return True
            else:
                print("Camera calibration failed!")
                return False
                
        finally:
            cap.release()
            cv2.destroyAllWindows()
    
    def select_board_corners_interactive_from_frame(self, frame) -> bool:
        """
        Interactive board corner selection from a static frame image.
        
        Args:
            frame: Input frame image
            
        Returns:
            True if corners were selected successfully
        """
        print("\n" + "="*60)
        print("    BOARD CORNER SELECTION")
        print("="*60)
        print("Click on the four corners of the chessboard in order:")
        print("1. a8 (Top-Left)")
        print("2. h8 (Top-Right)")
        print("3. h1 (Bottom-Right)")
        print("4. a1 (Bottom-Left)")
        print("Press 's' to save, 'r' to reset, 'q' to quit\n")

        if frame is None:
            print("Error: No frame provided")
            return False

        # Store corners for this session
        self._temp_corners = []
        
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                if len(self._temp_corners) < 4:
                    self._temp_corners.append((x, y))
                    print(f"Corner {len(self._temp_corners)}: ({x}, {y})")
                else:
                    print("All 4 corners already selected. Press 's' to save or 'r' to reset.")

        # Create window and set mouse callback
        window_name = "Select Board Corners"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, mouse_callback)
        
        # Resize window for better visibility
        height, width = frame.shape[:2]
        cv2.resizeWindow(window_name, min(width, 1200), min(height, 800))
        
        try:
            while True:
                # Create display image with current corners
                display_frame = frame.copy()
                
                # Draw current corners
                for i, (x, y) in enumerate(self._temp_corners):
                    cv2.circle(display_frame, (x, y), 8, (0, 255, 0), -1)
                    cv2.putText(display_frame, f"{i+1}", (x+10, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Draw instructions
                cv2.putText(display_frame, f"Corners selected: {len(self._temp_corners)}/4", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, "Press 's' to save, 'r' to reset, 'q' to quit", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow(window_name, display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # q or ESC
                    print("Corner selection cancelled")
                    return False
                elif key == ord('s'):  # Save
                    if len(self._temp_corners) == 4:
                        # Validate corners
                        if self._validate_corners(self._temp_corners):
                            self.board_corners = self._temp_corners.copy()
                            print(f"Corners saved: {self.board_corners}")
                            
                            # Calculate homography
                            self._calculate_homography_from_corners()
                            return True
                        else:
                            print("Invalid corner selection. Please try again.")
                            self._temp_corners = []
                    else:
                        print(f"Please select all 4 corners. Currently selected: {len(self._temp_corners)}")
                elif key == ord('r'):  # Reset
                    self._temp_corners = []
                    print("Corners reset. Please select again.")
                    
        except KeyboardInterrupt:
            print("\nCorner selection interrupted")
            return False
        finally:
            cv2.destroyWindow(window_name)
            self._temp_corners = []

    def _validate_corners(self, corners):
        """Validate that the selected corners form a reasonable rectangle."""
        if len(corners) != 4:
            return False
        
        # Check if corners form a reasonable quadrilateral
        # Basic checks: no duplicate points, reasonable distances
        for i in range(4):
            for j in range(i+1, 4):
                if corners[i] == corners[j]:
                    return False
        
        # Check minimum distance between corners
        min_distance = 50  # pixels
        for i in range(4):
            for j in range(i+1, 4):
                dist = np.sqrt((corners[i][0] - corners[j][0])**2 + (corners[i][1] - corners[j][1])**2)
                if dist < min_distance:
                    return False
        
        return True

    def _calculate_homography_from_corners(self):
        """Calculate homography matrix from the selected corners."""
        if len(self.board_corners) != 4:
            return False
        
        # Order corners properly as TL, TR, BR, BL (same as existing system)
        board_corners_array = self._order_quad(self.board_corners)
        
        # Define target corners (square board) - same format as existing system
        target_size = self.output_size if isinstance(self.output_size, int) else self.output_size[0]
        target_corners = np.array([
            [0, 0],
            [target_size-1, 0],
            [target_size-1, target_size-1],
            [0, target_size-1]
        ], dtype=np.float32)
        
        # Calculate homography
        self.homography_matrix = cv2.getPerspectiveTransform(board_corners_array, target_corners)
        self.inverse_homography_matrix = np.linalg.inv(self.homography_matrix)
        self.is_calibrated = True
        
        print(f"Homography matrix calculated successfully")
        print(f"Determinant: {np.linalg.det(self.homography_matrix):.6f}")
        print(f"Target corners: {target_corners}")
        print(f"Board corners (ordered): {board_corners_array}")
        
        # Save the calibration data immediately
        self.save_calibration_data()
        print("Calibration data saved to files")
        
        return True

    def _order_quad(self, pts):
        """Order quadrilateral corners as TL, TR, BR, BL (same as existing system)."""
        pts = np.asarray(pts, dtype=np.float32)
        s = pts.sum(axis=1)
        d = np.diff(pts, axis=1).ravel()
        tl = pts[np.argmin(s)]
        br = pts[np.argmax(s)]
        tr = pts[np.argmin(d)]
        bl = pts[np.argmax(d)]
        return np.array([tl, tr, br, bl], dtype=np.float32)

    def select_board_corners_interactive(self, camera_id=0, droidcam_ip=None) -> bool:
        """
        Interactive board corner selection with live camera feed.
        
        Args:
            camera_id: Camera device ID
            droidcam_ip: DroidCam IP address
            
        Returns:
            True if corners were selected successfully
        """
        print("\n" + "="*60)
        print("    BOARD CORNER SELECTION")
        print("="*60)
        print("Click on the four corners of the chessboard in order:")
        print("1. a8 (Top-Left)")
        print("2. h8 (Top-Right)")
        print("3. h1 (Bottom-Right)")
        print("4. a1 (Bottom-Left)")
        print("Press 's' to save, 'r' to reset, 'q' to quit\n")
        
        # Initialize camera
        cap = self._initialize_camera(camera_id)
        if cap is None:
            return False
        
        # Reset selection state
        self.corners = []
        self.current_corner = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.error("Failed to read frame from camera")
                    break
                
                # Undistort frame if we have camera calibration
                if self.camera_matrix is not None and self.dist_coeffs is not None:
                    frame = cv2.undistort(frame, self.camera_matrix, self.dist_coeffs)
                
                display_frame = frame.copy()
                
                # Draw selected corners
                for i, corner in enumerate(self.corners):
                    x, y = int(corner[0]), int(corner[1])
                    cv2.circle(display_frame, (x, y), 15, self.colors[i], -1)
                    cv2.putText(display_frame, self.labels[i], (x + 20, y - 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, self.colors[i], 3)
                
                # Draw quadrilateral if all corners selected
                if len(self.corners) == 4:
                    pts = np.array(self.corners, dtype=np.int32)
                    cv2.polylines(display_frame, [pts], True, (255, 255, 255), 3)
                
                # Add instructions
                if self.current_corner < 4:
                    cv2.putText(display_frame, f"Select {self.corner_names[self.current_corner]}", 
                               (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                else:
                    cv2.putText(display_frame, "All corners selected! Press 's' to save", 
                               (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                
                cv2.putText(display_frame, "Controls: 's'=save, 'r'=reset, 'q'=quit", 
                           (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Show frame
                cv2.namedWindow('Board Corner Selection', cv2.WINDOW_NORMAL)
                cv2.resizeWindow('Board Corner Selection', 1280, 720)
                cv2.imshow('Board Corner Selection', display_frame)
                
                # Set mouse callback
                cv2.setMouseCallback('Board Corner Selection', self._mouse_callback)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('s') and len(self.corners) == 4:
                    break
                elif key == ord('r'):
                    self.corners = []
                    self.current_corner = 0
                    print("Reset. Please select corners again.")
                elif key == ord('q'):
                    print("Corner selection cancelled by user")
                    return False
            
            if len(self.corners) == 4:
                # Validate and store corners
                self.board_corners = self.corners.copy()
                
                # Test homography
                success = self.transformer.calibrate(frame, self.board_corners)
                if success:
                    self.homography_matrix = self.transformer.homography_matrix
                    self.is_calibrated = True
                    
                    print("Board corner selection successful!")
                    print(f"Selected corners: {self.board_corners}")
                    
                    # Show validation
                    self._show_validation(frame)
                    
                    return True
                else:
                    print("Failed to calibrate homography with selected corners")
                    return False
            else:
                print("Invalid corner selection")
                return False
                
        finally:
            cap.release()
            cv2.destroyAllWindows()
    
    def _mouse_callback(self, event, x, y, flags, param):
        """Mouse callback for corner selection."""
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.current_corner < 4:
                self.corners.append((x, y))
                print(f"Selected {self.corner_names[self.current_corner]}: ({x}, {y})")
                self.current_corner += 1
    
    def _show_validation(self, frame):
        """Show validation of the selected corners."""
        print("\n" + "="*60)
        print("    VALIDATION")
        print("="*60)
        
        # Generate bird's eye view
        birdseye = self.transformer.transform_to_birdseye(frame)
        if birdseye is not None:
            # Add grid overlay
            birdseye_with_grid = self.transformer.draw_precise_grid(birdseye)
            
            # Show validation window
            cv2.namedWindow('Validation - Bird\'s Eye View', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('Validation - Bird\'s Eye View', 800, 800)
            cv2.imshow('Validation - Bird\'s Eye View', birdseye_with_grid)
            
            print("Is the board mapping correct? (y/n)")
            print("Press 'y' to confirm, 'n' to reject")
            
            while True:
                key = cv2.waitKey(1) & 0xFF
                if key == ord('y'):
                    print("Board mapping confirmed!")
                    cv2.destroyAllWindows()
                    return True
                elif key == ord('n'):
                    print("Board mapping rejected. Please try again.")
                    cv2.destroyAllWindows()
                    return False
        else:
            print("Failed to generate bird's eye view for validation")
            return False
    
    def _initialize_camera(self, camera_id=0):
        """Initialize camera capture."""
        from vision.camera_utils import initialize_camera_robust
        
        cap = initialize_camera_robust(camera_id)
        if cap is None:
            raise RuntimeError(f"Failed to open camera {camera_id}")
        
        return cap
    
    def run_full_calibration(self, camera_id=0) -> bool:
        """
        Run the complete calibration process with a single camera connection.
        
        Args:
            camera_id: Camera device ID
            droidcam_ip: DroidCam IP address
            
        Returns:
            True if calibration was successful
        """
        print("\n" + "="*80)
        print("    ENHANCED CALIBRATION SYSTEM")
        print("="*80)
        print("This will perform camera calibration and board corner selection.")
        print("The calibration data will be saved for future use.\n")
        
        # Check if calibration already exists
        if self.load_calibration_data():
            print("Existing calibration data found!")
            print(f"Camera calibration error: {self.calibration_error:.3f}px")
            print(f"Board corners: {self.board_corners}")
            print("Starting recalibration...")
        
        # Initialize camera once for the entire process
        cap = self._initialize_camera(camera_id)
        if cap is None:
            print("Failed to initialize camera!")
            return False
        
        try:
            # Step 1: Camera calibration
            print("\nStep 1: Camera Calibration")
            if not self._calibrate_camera_with_cap(cap):
                print("Camera calibration failed!")
                return False
            
            # Step 2: Board corner selection
            print("\nStep 2: Board Corner Selection")
            if not self._select_board_corners_with_cap(cap):
                print("Board corner selection failed!")
                return False
            
            # Step 3: Save calibration data
            print("\nStep 3: Saving Calibration Data")
            if self.save_calibration_data():
                print("Calibration data saved successfully!")
                print(f"Camera calibration error: {self.calibration_error:.3f}px")
                print(f"Board corners: {self.board_corners}")
                return True
            else:
                print("Failed to save calibration data!")
                return False
                
        finally:
            # Always release camera at the end
            cap.release()
            cv2.destroyAllWindows()
    
    def _calibrate_camera_with_cap(self, cap) -> bool:
        """
        Calibrate camera using an existing camera connection.
        
        Args:
            cap: OpenCV VideoCapture object
            
        Returns:
            True if calibration was successful
        """
        patterns = [(7, 7), (6, 6), (5, 5), (8, 8), (9, 9)]
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        
        objpoints = []
        imgpoints = []
        successful_pattern = None
        captured_count = 0
        num_images = 15
        
        print(f"Starting camera calibration with {num_images} images...")
        print("Press SPACE to capture, 'q' to quit")
        print("Move the chessboard to different positions and angles\n")
        
        try:
            while captured_count < num_images:
                ret, frame = cap.read()
                if not ret:
                    logger.error("Failed to read frame from camera")
                    break
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                best_corners = None
                best_pattern = None
                
                # Try different pattern sizes
                for pattern_size in patterns:
                    ret_corners, chess_corners = cv2.findChessboardCorners(
                        gray, pattern_size,
                        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
                    )
                    if ret_corners:
                        best_corners = chess_corners
                        best_pattern = pattern_size
                        break
                
                display_frame = frame.copy()
                cv2.putText(display_frame, f"Captured: {captured_count}/{num_images}", (10, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                
                if best_corners is not None:
                    # Refine corners
                    refined_corners = cv2.cornerSubPix(
                        gray, best_corners, (11, 11), (-1, -1), criteria
                    )
                    
                    # Draw detected pattern
                    cv2.drawChessboardCorners(display_frame, best_pattern, refined_corners, True)
                    cv2.putText(display_frame, f"Pattern: {best_pattern}", (10, 80),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(display_frame, "Press SPACE to capture", (10, 120),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    
                    # Prepare object points
                    objp = np.zeros((best_pattern[0] * best_pattern[1], 3), np.float32)
                    objp[:, :2] = np.mgrid[0:best_pattern[0], 0:best_pattern[1]].T.reshape(-1, 2)
                else:
                    cv2.putText(display_frame, "No chessboard detected", (10, 80),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(display_frame, "Move chessboard and try again", (10, 120),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Show frame
                cv2.namedWindow('Camera Calibration', cv2.WINDOW_NORMAL)
                cv2.resizeWindow('Camera Calibration', 1280, 720)
                cv2.imshow('Camera Calibration', display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord(' '):  # Space
                    if best_corners is not None:
                        objpoints.append(objp)
                        imgpoints.append(refined_corners)
                        captured_count += 1
                        print(f"Captured image {captured_count}/{num_images}")
                    else:
                        print("No chessboard pattern detected in current frame!")
                elif key == ord('q'):
                    print("Calibration cancelled by user")
                    break
            
            if captured_count < 10:
                print(f"Not enough images captured ({captured_count}). Need at least 10.")
                return False
            
            print(f"Calibrating camera with {captured_count} images...")
            
            # Perform calibration with conservative distortion modeling
            flags = cv2.CALIB_FIX_K3  # Fix k3 to 0 to prevent extreme distortion
            ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
                objpoints, imgpoints, gray.shape[::-1], None, None, flags=flags
            )
            
            if ret:
                # Calculate reprojection error
                total_error = 0
                for i in range(len(objpoints)):
                    imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
                    error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
                    total_error += error
                mean_error = total_error / len(objpoints)
                
                # Validate distortion coefficients are reasonable
                k1, k2, p1, p2, k3 = dist_coeffs[0] if len(dist_coeffs[0]) >= 5 else (0, 0, 0, 0, 0)
                
                # Check if distortion coefficients are within reasonable bounds
                if abs(k1) > 1.0 or abs(k2) > 1.0 or abs(k3) > 1.0:
                    print(f"WARNING: Extreme distortion coefficients detected!")
                    print(f"k1={k1:.3f}, k2={k2:.3f}, k3={k3:.3f}")
                    print("This may cause visual distortion. Consider recalibrating with better conditions.")
                    
                    # Optionally, clamp extreme values
                    dist_coeffs_clamped = dist_coeffs.copy()
                    dist_coeffs_clamped[0][0] = max(-1.0, min(1.0, k1))  # k1
                    dist_coeffs_clamped[0][1] = max(-1.0, min(1.0, k2))  # k2
                    if len(dist_coeffs_clamped[0]) > 4:
                        dist_coeffs_clamped[0][4] = max(-1.0, min(1.0, k3))  # k3
                    
                    print("Using clamped distortion coefficients for better stability.")
                    dist_coeffs = dist_coeffs_clamped
                
                # Store calibration data
                self.camera_matrix = camera_matrix
                self.dist_coeffs = dist_coeffs
                self.calibration_error = mean_error
                
                print("Camera calibration successful!")
                print(f"Mean reprojection error: {mean_error:.3f} pixels")
                print(f"Distortion coefficients: k1={k1:.3f}, k2={k2:.3f}, k3={k3:.3f}")
                
                return True
            else:
                print("Camera calibration failed!")
                return False
                
        except Exception as e:
            logger.error(f"Camera calibration error: {e}")
            return False
    
    def _select_board_corners_with_cap(self, cap) -> bool:
        """
        Select board corners using an existing camera connection.
        
        Args:
            cap: OpenCV VideoCapture object
            
        Returns:
            True if corners were selected successfully
        """
        print("\n" + "="*60)
        print("    BOARD CORNER SELECTION")
        print("="*60)
        print("Click on the four corners of the chessboard in order:")
        print("1. a8 (Top-Left)")
        print("2. h8 (Top-Right)")
        print("3. h1 (Bottom-Right)")
        print("4. a1 (Bottom-Left)")
        print("Press 's' to save, 'r' to reset, 'q' to quit\n")
        
        # Reset selection state
        self.corners = []
        self.current_corner = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.error("Failed to read frame from camera")
                    break
                
                # Undistort frame if we have camera calibration
                if self.camera_matrix is not None and self.dist_coeffs is not None:
                    frame = cv2.undistort(frame, self.camera_matrix, self.dist_coeffs)
                
                display_frame = frame.copy()
                
                # Draw selected corners
                for i, corner in enumerate(self.corners):
                    x, y = int(corner[0]), int(corner[1])
                    cv2.circle(display_frame, (x, y), 15, self.colors[i], -1)
                    cv2.putText(display_frame, self.labels[i], (x + 20, y - 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, self.colors[i], 3)
                
                # Draw quadrilateral if all corners selected
                if len(self.corners) == 4:
                    pts = np.array(self.corners, dtype=np.int32)
                    cv2.polylines(display_frame, [pts], True, (255, 255, 255), 3)
                
                # Add instructions
                if self.current_corner < 4:
                    cv2.putText(display_frame, f"Select {self.corner_names[self.current_corner]}", 
                               (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                else:
                    cv2.putText(display_frame, "All corners selected! Press 's' to save", 
                               (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                
                cv2.putText(display_frame, "Controls: 's'=save, 'r'=reset, 'q'=quit", 
                           (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Show frame
                cv2.namedWindow('Board Corner Selection', cv2.WINDOW_NORMAL)
                cv2.resizeWindow('Board Corner Selection', 1280, 720)
                cv2.imshow('Board Corner Selection', display_frame)
                
                # Set mouse callback
                cv2.setMouseCallback('Board Corner Selection', self._mouse_callback)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('s') and len(self.corners) == 4:
                    break
                elif key == ord('r'):
                    self.corners = []
                    self.current_corner = 0
                    print("Reset. Please select corners again.")
                elif key == ord('q'):
                    print("Corner selection cancelled by user")
                    return False
            
            if len(self.corners) == 4:
                # Validate and store corners
                self.board_corners = self.corners.copy()
                
                # Test homography
                success = self.transformer.calibrate(frame, self.board_corners)
                if success:
                    self.homography_matrix = self.transformer.homography_matrix
                    self.is_calibrated = True
                    
                    print("Board corner selection successful!")
                    print(f"Selected corners: {self.board_corners}")
                    
                    # Show validation
                    self._show_validation(frame)
                    
                    return True
                else:
                    print("Failed to calibrate homography with selected corners")
                    return False
            else:
                print("Invalid corner selection")
                return False
                
        except Exception as e:
            logger.error(f"Board corner selection error: {e}")
            return False
    
    def get_calibration_status(self) -> Dict[str, Any]:
        """
        Get current calibration status.
        
        Returns:
            Dictionary with calibration status information
        """
        return {
            'camera_calibrated': self.camera_matrix is not None,
            'board_calibrated': self.is_calibrated,
            'calibration_error': self.calibration_error,
            'board_corners': self.board_corners,
            'homography_matrix': self.homography_matrix is not None
        }


def main():
    """Main function for calibration system."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced Camera and Board Calibration System')
    parser.add_argument('--camera', type=int, default=0, help='Camera device ID (default: 0)')
    parser.add_argument('--droidcam', type=str, help='DroidCam IP address')
    parser.add_argument('--output-size', type=int, default=800, help='Bird\'s eye view output size (default: 800)')
    
    args = parser.parse_args()
    
    # Create calibration system
    calibration_system = EnhancedCalibrationSystem(args.output_size)
    
    # Run full calibration
    success = calibration_system.run_full_calibration(args.camera, args.droidcam)
    
    if success:
        print("\nCalibration completed successfully!")
        status = calibration_system.get_calibration_status()
        print(f"Status: {status}")
    else:
        print("\nCalibration failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
