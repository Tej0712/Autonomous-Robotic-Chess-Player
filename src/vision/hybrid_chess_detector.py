import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
import logging
from pathlib import Path


# Import both detectors
from .integrated_chess_detector import IntegratedChessDetector
from .fallback_chess_detector import FallbackChessDetector
from .chess_state_validator import ChessStateValidator

logger = logging.getLogger(__name__)

class HybridChessDetector:
    """
    Hybrid chess detector that tries integrated approach first,
    then falls back to YOLO-only detection if board detection fails.
    """

    def __init__(self, yolo_weights_path: Optional[str] = None, output_size: int = 800):
        """
        Initialize the hybrid chess detector.

        Args:
            yolo_weights_path: Path to the trained YOLO model weights
            output_size: Desired size for the bird's eye view of the chessboard
        """
        self.integrated_detector = IntegratedChessDetector(yolo_weights_path, output_size)
        self.fallback_detector = FallbackChessDetector(yolo_weights_path)
        self.validator = ChessStateValidator()
        self.yolo_weights_path = yolo_weights_path
        self.output_size = output_size

    def process_image(self, image: np.ndarray) -> Dict:
        """
        Process an image using hybrid approach.

        Args:
            image: Input image (BGR format)

        Returns:
            A dictionary containing processing results
        """
        logger.info("Attempting integrated approach (board detection + YOLO)...")
        
        # Try integrated approach first
        integrated_results = self.integrated_detector.process_image(image)
        
        if integrated_results['success']:
            logger.info("Integrated approach successful!")
            # Validate and correct the results
            validated_results = self._validate_and_correct_results(integrated_results)
            validated_results['method_used'] = 'integrated'
            return validated_results
        else:
            logger.warning(f"Integrated approach failed: {integrated_results['error_message']}")
            logger.info("Falling back to YOLO-only detection...")
            
            # Fall back to YOLO-only detection
            fallback_results = self.fallback_detector.process_image(image)
            
            if fallback_results['success']:
                logger.info("Fallback approach successful!")
                # Validate and correct the results
                validated_results = self._validate_and_correct_results(fallback_results)
                validated_results['method_used'] = 'fallback'
                return validated_results
            else:
                logger.error(f"Both approaches failed. Fallback error: {fallback_results['error_message']}")
                return {
                    'success': False,
                    'detected_pieces': [],
                    'piece_fen': None,
                    'piece_map': {},
                    'warped_board': None,
                    'detections': [],
                    'error_message': f"Integrated failed: {integrated_results['error_message']} | "
                    f"Fallback failed: {fallback_results['error_message']}",
                    'method_used': 'failed'
                }


    def create_comprehensive_visualization(self, image: np.ndarray, results: Dict) -> np.ndarray:
        """
        Create comprehensive visualization based on the method used.
        
        Args:
            image: Input image
            results: Processing results
            
        Returns:
            Image with comprehensive visualization
        """
        if results['method_used'] == 'integrated':
            # Use integrated detector's visualization
            if 'corners_image' in results and results['corners_image'] is not None:
                return results['corners_image']
            else:
                return image
        elif results['method_used'] == 'fallback':
            # Use fallback detector's visualization
            return self.fallback_detector.create_visualization(image, results['piece_detections'])
        else:
            return image
    
    def _validate_and_correct_results(self, results: Dict) -> Dict:
        """
        Validate and correct detection results using chess state validator.
        
        Args:
            results: Original detection results
            
        Returns:
            Validated and corrected results
        """
        if not results['success'] or not results['piece_detections']:
            return results
        
        # Convert piece detections to format expected by validator
        detections = []
        for piece in results['piece_detections']:
            if len(piece) >= 3:
                class_name, x_norm, y_norm = piece[0], piece[1], piece[2]
                confidence = piece[3] if len(piece) > 3 else 0.5
                detections.append((class_name, x_norm, y_norm, confidence))
        
        # Validate and correct
        validation_results = self.validator.validate_and_correct_detections(detections)
        
        # Update results with validated FEN
        results['fen'] = validation_results['corrected_fen']
        results['validation_confidence'] = validation_results['confidence_score']
        results['validation_passed'] = validation_results['validation_passed']
        
        if validation_results['corrections_made']:
            logger.info(f"Applied {len(validation_results['corrections_made'])} corrections")
        
        return results
