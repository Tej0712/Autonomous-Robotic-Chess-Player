"""
Enhanced Vision Pipeline with Fallback Detection

This module provides a robust vision pipeline that combines:
- Primary YOLO-based piece detection
- Fallback heatmap and movement detection
- Blind chess game logic
- Multiple detection method ensemble
- Seamless integration with gameplay systems
"""

import cv2
import numpy as np
import logging
import time
import json
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from datetime import datetime

# Import existing components
from vision.enhanced_chessboard_detector import EnhancedChessBoardDetector
from vision.enhanced_homography_transformer import EnhancedHomographyTransformer
from vision.enhanced_calibration_system import EnhancedCalibrationSystem
from vision.pipeline.fen_pipeline import fen_from_yolo
from vision.fallback_detection_system import FallbackDetectionSystem

logger = logging.getLogger(__name__)


class EnhancedVisionPipeline:
    """
    Enhanced vision pipeline with comprehensive fallback mechanisms.
    """
    
    def __init__(self, yolo_weights_path: Optional[str] = None, board_size: int = 800):
        """
        Initialize the enhanced vision pipeline.
        
        Args:
            yolo_weights_path: Path to YOLO model weights
            board_size: Size for warped board output
        """
        self.board_size = board_size
        
        # Core components
        self.detector = EnhancedChessBoardDetector()
        self.transformer = EnhancedHomographyTransformer(output_size=board_size)
        self.calibration_system = EnhancedCalibrationSystem(output_size=board_size)
        self.fallback_system = FallbackDetectionSystem(board_size)
        
        # YOLO model
        self.yolo_model = None
        if yolo_weights_path and Path(yolo_weights_path).exists():
            try:
                from ultralytics import YOLO
                self.yolo_model = YOLO(yolo_weights_path)
                logger.info(f"YOLO model loaded from {yolo_weights_path}")
            except Exception as e:
                logger.warning(f"Failed to load YOLO model: {e}")
        
        # State tracking
        self.last_successful_detection = None
        self.consecutive_failures = 0
        self.detection_history = []
        self.fallback_active = False
        
        # Performance tracking
        self.stats = {
            'total_detections': 0,
            'successful_detections': 0,
            'fallback_detections': 0,
            'yolo_detections': 0,
            'heatmap_detections': 0,
            'movement_detections': 0,
            'avg_processing_time': 0.0
        }
        
        # Load existing calibration
        self._load_calibration_data()
        
        logger.info("Enhanced Vision Pipeline initialized")
    
    def _load_calibration_data(self):
        """Load existing calibration data."""
        if self.calibration_system.load_calibration_data():
            # Apply calibration to transformer
            if self.calibration_system.camera_matrix is not None:
                self.transformer.set_camera_params(
                    self.calibration_system.camera_matrix,
                    self.calibration_system.dist_coeffs
                )
            
            if self.calibration_system.board_corners:
                self.transformer.homography_matrix = self.calibration_system.homography_matrix
                self.transformer.inverse_homography_matrix = np.linalg.inv(
                    self.calibration_system.homography_matrix
                ) if self.calibration_system.homography_matrix is not None else None
                self.transformer.has_homography = self.calibration_system.homography_matrix is not None
                self.transformer.is_calibrated = self.calibration_system.is_calibrated
                self.transformer.last_corners = self.calibration_system.board_corners
                
                logger.info("Calibration data loaded successfully")
        else:
            logger.info("No calibration data found")
    
    def process_image(self, image: np.ndarray, confidence_threshold: float = 0.25) -> Dict[str, Any]:
        """
        Process an image through the enhanced vision pipeline.
        
        Args:
            image: Input image
            confidence_threshold: YOLO confidence threshold
            
        Returns:
            Dictionary with detection results
        """
        start_time = time.time()
        
        results = {
            'success': False,
            'fen': None,
            'piece_map': {},
            'detected_pieces': [],
            'corners': None,
            'warped_board': None,
            'confidence': 0.0,
            'method_used': 'none',
            'fallback_active': False,
            'error_message': '',
            'processing_time': 0.0,
            'timestamp': time.time()
        }
        
        try:
            # Step 1: Detect board corners
            corners = self._detect_board_corners(image)
            if not corners or len(corners) != 4:
                results['error_message'] = "Board corner detection failed"
                return results
            
            results['corners'] = corners
            
            # Step 2: Generate bird's eye view
            warped_board = self._generate_birdseye_view(image, corners)
            if warped_board is None:
                results['error_message'] = "Bird's eye view generation failed"
                return results
            
            results['warped_board'] = warped_board
            
            # Step 3: Primary detection (YOLO)
            yolo_results = self._run_yolo_detection(image, confidence_threshold)
            
            # Step 4: Fallback detection
            fallback_results = self.fallback_system.detect_board_state(
                warped_board, yolo_results.get('detected_pieces', [])
            )
            
            # Step 5: Combine results
            final_results = self._combine_detection_results(yolo_results, fallback_results)
            
            # Update results
            results.update(final_results)
            results['success'] = results['confidence'] > 0.5
            results['processing_time'] = time.time() - start_time
            
            # Update statistics
            self._update_statistics(results)
            
            # Store successful detection
            if results['success']:
                self.last_successful_detection = results
                self.consecutive_failures = 0
            else:
                self.consecutive_failures += 1
            
            # Store in history
            self.detection_history.append(results)
            if len(self.detection_history) > 50:
                self.detection_history = self.detection_history[-50:]
            
            logger.info(f"Vision processing completed: {results['method_used']}, "
                       f"confidence: {results['confidence']:.2f}, "
                       f"time: {results['processing_time']:.3f}s")
            
        except Exception as e:
            logger.error(f"Error in vision processing: {e}")
            results['error_message'] = str(e)
            results['processing_time'] = time.time() - start_time
            self.consecutive_failures += 1
        
        return results
    
    def _detect_board_corners(self, image: np.ndarray) -> Optional[List[Tuple[float, float]]]:
        """Detect board corners using the enhanced detector."""
        try:
            # Use saved corners if available and calibration is good
            if (self.calibration_system.is_calibrated and 
                self.calibration_system.board_corners and
                self.consecutive_failures < 3):
                return self.calibration_system.board_corners
            
            # Otherwise, detect corners
            corners = self.detector.detect_board_corners(image, method='auto')
            return corners if len(corners) == 4 else None
            
        except Exception as e:
            logger.error(f"Error detecting board corners: {e}")
            return None
    
    def _generate_birdseye_view(self, image: np.ndarray, corners: List[Tuple[float, float]]) -> Optional[np.ndarray]:
        """Generate bird's eye view of the board."""
        try:
            # Use saved homography if available
            if (self.calibration_system.is_calibrated and 
                self.calibration_system.homography_matrix is not None):
                self.transformer.homography_matrix = self.calibration_system.homography_matrix
                self.transformer.inverse_homography_matrix = np.linalg.inv(
                    self.calibration_system.homography_matrix
                )
                self.transformer.has_homography = True
                self.transformer.is_calibrated = True
                self.transformer.last_corners = corners
            else:
                # Calibrate homography
                if not self.transformer.calibrate(image, corners):
                    return None
            
            # Generate bird's eye view
            warped = self.transformer.transform_to_birdseye(image)
            return warped
            
        except Exception as e:
            logger.error(f"Error generating bird's eye view: {e}")
            return None
    
    def _run_yolo_detection(self, image: np.ndarray, confidence_threshold: float) -> Dict[str, Any]:
        """Run YOLO detection on the image."""
        results = {
            'detected_pieces': [],
            'fen': None,
            'piece_map': {},
            'confidence': 0.0,
            'method_used': 'yolo'
        }
        
        if self.yolo_model is None:
            return results
        
        try:
            # Run YOLO detection
            yolo_results = self.yolo_model.predict(
                source=image,
                imgsz=640,
                conf=confidence_threshold,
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
            
            # Generate FEN if pieces detected
            if detected_pieces:
                try:
                    fen_results = fen_from_yolo(
                        image, detected_pieces, results.get('corners'),
                        board_size=self.board_size
                    )
                    results.update(fen_results)
                    results['confidence'] = np.mean([conf for _, _, conf in detected_pieces])
                except Exception as e:
                    logger.warning(f"FEN generation failed: {e}")
                    results['fen'] = "8/8/8/8/8/8/8/8"
            else:
                results['fen'] = "8/8/8/8/8/8/8/8"
            
            self.stats['yolo_detections'] += 1
            
        except Exception as e:
            logger.error(f"YOLO detection failed: {e}")
        
        return results
    
    def _combine_detection_results(self, yolo_results: Dict, fallback_results: Dict) -> Dict[str, Any]:
        """Combine YOLO and fallback detection results."""
        combined = {
            'fen': None,
            'piece_map': {},
            'detected_pieces': [],
            'confidence': 0.0,
            'method_used': 'none',
            'fallback_active': False
        }
        
        # Determine which results to use
        yolo_confidence = yolo_results.get('confidence', 0.0)
        fallback_confidence = fallback_results.get('confidence', 0.0)
        
        # Use YOLO if confidence is high enough
        if yolo_confidence > 0.6 and yolo_results.get('fen'):
            combined.update({
                'fen': yolo_results['fen'],
                'piece_map': yolo_results.get('piece_map', {}),
                'detected_pieces': yolo_results.get('detected_pieces', []),
                'confidence': yolo_confidence,
                'method_used': 'yolo_detection',
                'fallback_active': False
            })
        # Use fallback if YOLO confidence is low
        elif fallback_confidence > 0.4 and fallback_results.get('fen'):
            combined.update({
                'fen': fallback_results['fen'],
                'piece_map': fallback_results.get('piece_map', {}),
                'detected_pieces': fallback_results.get('detected_pieces', []),
                'confidence': fallback_confidence,
                'method_used': fallback_results.get('method_used', 'fallback'),
                'fallback_active': True
            })
        # Use YOLO as fallback if fallback confidence is also low
        elif yolo_results.get('fen'):
            combined.update({
                'fen': yolo_results['fen'],
                'piece_map': yolo_results.get('piece_map', {}),
                'detected_pieces': yolo_results.get('detected_pieces', []),
                'confidence': yolo_confidence * 0.8,  # Reduce confidence
                'method_used': 'yolo_fallback',
                'fallback_active': True
            })
        else:
            # No valid detection
            combined.update({
                'fen': "8/8/8/8/8/8/8/8",
                'confidence': 0.0,
                'method_used': 'none',
                'fallback_active': True
            })
        
        return combined
    
    def _update_statistics(self, results: Dict[str, Any]):
        """Update processing statistics."""
        self.stats['total_detections'] += 1
        
        if results['success']:
            self.stats['successful_detections'] += 1
        
        if results['fallback_active']:
            self.stats['fallback_detections'] += 1
        
        method = results.get('method_used', 'none')
        if 'yolo' in method:
            self.stats['yolo_detections'] += 1
        elif 'heatmap' in method:
            self.stats['heatmap_detections'] += 1
        elif 'movement' in method:
            self.stats['movement_detections'] += 1
        
        # Update average processing time
        processing_time = results.get('processing_time', 0.0)
        if self.stats['total_detections'] == 1:
            self.stats['avg_processing_time'] = processing_time
        else:
            self.stats['avg_processing_time'] = (
                (self.stats['avg_processing_time'] * (self.stats['total_detections'] - 1) + processing_time) /
                self.stats['total_detections']
            )
    
    def get_detection_statistics(self) -> Dict[str, Any]:
        """Get detection statistics."""
        stats = self.stats.copy()
        
        if stats['total_detections'] > 0:
            stats['success_rate'] = stats['successful_detections'] / stats['total_detections']
            stats['fallback_rate'] = stats['fallback_detections'] / stats['total_detections']
        else:
            stats['success_rate'] = 0.0
            stats['fallback_rate'] = 0.0
        
        # Add fallback system statistics
        fallback_stats = self.fallback_system.get_detection_statistics()
        stats.update(fallback_stats)
        
        return stats
    
    def reset_statistics(self):
        """Reset all statistics."""
        self.stats = {
            'total_detections': 0,
            'successful_detections': 0,
            'fallback_detections': 0,
            'yolo_detections': 0,
            'heatmap_detections': 0,
            'movement_detections': 0,
            'avg_processing_time': 0.0
        }
        self.detection_history.clear()
        self.consecutive_failures = 0
        self.fallback_system.reset_detection_state()
        logger.info("Statistics reset")
    
    def save_detection_data(self, results: Dict[str, Any], output_dir: Path):
        """Save detection data for analysis."""
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save results as JSON
            results_file = output_dir / "detection_results.json"
            with open(results_file, 'w') as f:
                # Convert numpy arrays to lists for JSON serialization
                json_results = self._convert_for_json(results)
                json.dump(json_results, f, indent=2)
            
            # Save warped board if available
            if results.get('warped_board') is not None:
                warped_file = output_dir / "warped_board.jpg"
                cv2.imwrite(str(warped_file), results['warped_board'])
            
            logger.info(f"Detection data saved to {output_dir}")
            
        except Exception as e:
            logger.error(f"Error saving detection data: {e}")
    
    def _convert_for_json(self, obj):
        """Convert numpy arrays and other non-serializable objects for JSON."""
        if isinstance(obj, dict):
            return {key: self._convert_for_json(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_for_json(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        else:
            return obj


# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Test the enhanced vision pipeline
    print("Testing Enhanced Vision Pipeline...")
    
    # Create pipeline
    pipeline = EnhancedVisionPipeline()
    
    # Test with sample image
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Process image
    results = pipeline.process_image(test_image)
    print(f"Detection results: {results}")
    
    # Get statistics
    stats = pipeline.get_detection_statistics()
    print(f"Statistics: {stats}")
    
    print("Enhanced vision pipeline test completed!")
