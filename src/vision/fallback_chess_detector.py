import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
import logging
from ultralytics import YOLO
from pathlib import Path
from .pipeline.fen_pipeline import fen_from_yolo

logger = logging.getLogger(__name__)

class FallbackChessDetector:
    """
    Fallback chess detector that uses YOLO piece detection to infer board boundaries
    when traditional board detection fails.
    """

    def __init__(self, yolo_weights_path: Optional[str] = None):
        """
        Initialize the fallback chess detector.

        Args:
            yolo_weights_path: Path to the trained YOLO model weights
        """
        self.yolo_model = None
        self.yolo_weights_path = yolo_weights_path

        if self.yolo_weights_path:
            try:
                self.yolo_model = YOLO(self.yolo_weights_path)
                logger.info(f"YOLO model loaded from: {self.yolo_weights_path}")
            except Exception as e:
                logger.warning(f"Failed to load YOLO model: {e}")
                self.yolo_model = None

        # Define piece class names (matching Kaggle dataset)
        self.piece_names = [
            "bishop", "black-bishop", "black-king", "black-knight", "black-pawn",
            "black-queen", "black-rook", "white-bishop", "white-king", "white-knight",
            "white-pawn", "white-queen", "white-rook"
        ]

    def process_image(self, image: np.ndarray, board_corners: Optional[List[Tuple[int,int]]] = None) -> Dict:
        """
        Process an image using YOLO piece detection to infer board state.

        Args:
            image: Input image (BGR format)
            List of 4 board corner points (for homography)

        Returns:
            A dictionary with detections and (if corners available) piece_fen
        """
        results = {
            'success': False,
            'detected_pieces': [],
            'piece_fen': None,
            'piece_map': {},
            'warped_board': None,
            'detections': [],
            'error_message': ''
        }

        try:
            if self.yolo_model is None:
                results['error_message'] = "YOLO model not available"
                return results

            # Step 1: Detect pieces with YOLO
            logger.info("Step 1: Detecting chess pieces with YOLO...")
            yolo_results = self.yolo_model.predict(
                source=image,
                imgsz=640,
                conf=0.15,  # Lower confidence to catch more pieces
                verbose=False
            )

            detected_pieces = []
            for r in yolo_results:
                if r.boxes is not None:
                    # Store full YOLO bounding boxes so fen_pipeline can use them when calling enchanced_homography
                    for *xyxy, conf, cls in r.boxes.data:
                        x1, y1, x2, y2 = [float(v.item()) for v in xyxy]
                        conf = float(conf.item())
                        label = r.names[int(cls.item())]  # class name from YOLO
                        detected_pieces.append((label, (x1, y1, x2, y2), conf))

                    # for *xyxy, conf, cls in r.boxes.data:
                    #     class_id = int(cls)
                    #     if class_id < len(self.piece_names):
                    #         class_name = self.piece_names[class_id]
                    #         # Convert to normalized coordinates
                    #         x_center = (xyxy[0] + xyxy[2]) / 2 / image.shape[1]
                    #         y_center = (xyxy[1] + xyxy[3]) / 2 / image.shape[0]
                    #         detected_pieces.append((class_name, x_center.item(), y_center.item(), conf.item()))

            results['piece_detections'] = detected_pieces
            logger.info(f"Detected {len(detected_pieces)} pieces")

            # Step 2: Generate FEN string (now passes detections to fen_pipeline (if corners provided))
            if detected_pieces and board_corners is not None:
                pipeline_results = fen_from_yolo(image, detected_pieces, board_corners)
                results.update(pipeline_results)
            
            # logger.info("Step 2: Generating FEN string...")
            # if detected_pieces:
            #     # Convert piece detections to FEN format
            #     fen_string = self._generate_fen_from_detections(detected_pieces)
            #     results['fen'] = fen_string
            # else:
            #     results['fen'] = '8/8/8/8/8/8/8/8'  # Empty board

            results['success'] = True
            logger.info(f"Processing complete! Generated FEN: {results['fen']}")
            return results

        except Exception as e:
            results['error_message'] = f"Processing failed: {e}"
            logger.error(results['error_message'])
            return results

    def _generate_fen_from_detections(self, detections: List[Tuple[str, float, float, float]]) -> str:
        """
        Generate FEN string from piece detections.
        
        Args:
            detections: List of (class_name, x_norm, y_norm, confidence) tuples
            
        Returns:
            FEN string representation of the board
        """
        # Initialize empty 8x8 board
        board = [['' for _ in range(8)] for _ in range(8)]
        
        # Map piece names to FEN notation
        piece_map = {
            'white-pawn': 'P', 'white-rook': 'R', 'white-knight': 'N',
            'white-bishop': 'B', 'white-queen': 'Q', 'white-king': 'K',
            'black-pawn': 'p', 'black-rook': 'r', 'black-knight': 'n',
            'black-bishop': 'b', 'black-queen': 'q', 'black-king': 'k'
        }
        
        # Place pieces on board
        for class_name, x_norm, y_norm, confidence in detections:
            if class_name in piece_map:
                # Convert normalized coordinates to board coordinates
                col = int(x_norm * 8)
                row = int(y_norm * 8)
                
                # Ensure coordinates are within bounds
                col = max(0, min(7, col))
                row = max(0, min(7, row))
                
                # Only place if confidence is high enough
                if confidence > 0.2:
                    board[row][col] = piece_map[class_name]
        
        # Convert board to FEN notation
        fen_rows = []
        for row in board:
            fen_row = ''
            empty_count = 0
            
            for cell in row:
                if cell == '':
                    empty_count += 1
                else:
                    if empty_count > 0:
                        fen_row += str(empty_count)
                        empty_count = 0
                    fen_row += cell
            
            if empty_count > 0:
                fen_row += str(empty_count)
            
            fen_rows.append(fen_row)
        
        return '/'.join(fen_rows)

    def create_visualization(self, image: np.ndarray, detections: List[Tuple[str, float, float, float]]) -> np.ndarray:
        """
        Create visualization of detected pieces on the image.
        
        Args:
            image: Input image
            detections: List of detected pieces
            
        Returns:
            Image with piece detections visualized
        """
        vis_image = image.copy()
        
        for label, (x1, y1, x2, y2), conf in detections:
            cv2.rectangle(vis_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(vis_image, f"{label} ({conf:.2f})",
                (int(x1), int(y1) - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


        # for class_name, x_norm, y_norm, confidence in detections:
        #     # Convert normalized coordinates to pixel coordinates
        #     x_pixel = int(x_norm * image.shape[1])
        #     y_pixel = int(y_norm * image.shape[0])
            
        #     # Draw circle and label
        #     cv2.circle(vis_image, (x_pixel, y_pixel), 15, (0, 255, 0), -1)
        #     cv2.putText(vis_image, f'{class_name} ({confidence:.2f})', 
        #                (x_pixel + 20, y_pixel - 10), 
        #                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return vis_image
