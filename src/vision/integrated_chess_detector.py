import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
import logging
from ultralytics import YOLO
from pathlib import Path

from vision.pipeline.fen_pipeline import fen_from_yolo

# Import enhanced vision components
from .enhanced_chessboard_detector import EnhancedChessBoardDetector
from .enhanced_homography_transformer import EnhancedHomographyTransformer # Shouldn't need now as this is done in fen pipeline

logger = logging.getLogger(__name__)

class IntegratedChessDetector:
    """
    Integrates chessboard detection, homography transformation,
    YOLO piece detection, and FEN generation.
    """

    def __init__(self, yolo_weights_path: Optional[str] = None, output_size: int = 800):
        """
        Initializes the integrated chess detector.

        Args:
            yolo_weights_path: Path to the trained YOLO model weights
            output_size: Desired size for the bird's eye view of the chessboard
        """
        self.output_size = output_size
        self.board_detector = EnhancedChessBoardDetector()
        self.homography_transformer = EnhancedHomographyTransformer(output_size=output_size)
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

    def process_image(self, image: np.ndarray) -> Dict:
        """
        Processes an image to detect the chessboard, run yolo for piece detection, use fen_pipeline to maap detections into piece_fen

        Args:
            image: Input image (BGR format)

        Returns:
            A dictionary containing processing results
        """
        results = {
            'success': False,
            'detected_pieces': [],
            'piece_fen': None,
            'piece_map': {},
            'warped_board': None,
            'detections': [],        
            'corners_image': None,
            'error_message': ''
        }

        try:
            # Step 1: Detect board corners
            logger.info("Step 1: Detecting board corners...")
            corners = self.board_detector.detect_board_corners(image, method='auto')
            if not corners:
                results['error_message'] = "Failed to detect board corners"
                return results

            results['corners_image'] = self.board_detector.visualize_corners(image.copy(), corners)

            # Step 2: YOLO piece detection
            if self.yolo_model is None:
                results['error_message'] = "YOLO model not available"
                return results

            detected_pieces = []
            yolo_results = self.yolo_model.predict(
                source=image,
                imgsz=640,
                conf=0.25,
                verbose=False
            )

            for r in yolo_results:
                if r.boxes is None:
                    continue
                for *xyxy, conf, cls in r.boxes.data:
                    x1, y1, x2, y2 = [float(v.item()) for v in xyxy]
                    conf = float(conf.item())
                    label = r.names[int(cls.item())]
                    detected_pieces.append((label, (x1, y1, x2, y2), conf))

            results['detected_pieces'] = detected_pieces
            logger.info(f"Detected {len(detected_pieces)} pieces")

            # Step 3: Convert to piece_fen using fen_pipeline
            if detected_pieces:
                pipeline_results = fen_from_yolo(image, detected_pieces, corners, board_size=self.output_size)
                results.update(pipeline_results)
            else:
                # Generate empty board FEN when no pieces detected
                results['piece_fen'] = "8/8/8/8/8/8/8/8"
                results['piece_map'] = {}
                results['warped_board'] = None
                results['detections'] = []

            results['success'] = True
            logger.info(f"Integrated pipeline produced FEN: {results.get('piece_fen')}")
            return results

        except Exception as e:
            results['error_message'] = f"Processing failed: {e}"
            logger.error(results['error_message'])
            return results

        #     # Step 2: Calibrate homography
        #     logger.info("Step 2: Calibrating homography...")
        #     if not self.homography_transformer.calibrate(image, corners):
        #         results['error_message'] = "Homography calibration failed"
        #         return results

        #     # Step 3: Generate bird's eye view
        #     logger.info("Step 3: Generating bird's eye view...")
        #     birdseye_view = self.homography_transformer.warp_image(image)
        #     if birdseye_view is None:
        #         results['error_message'] = "Bird's eye view transformation failed"
        #         return results
        #     results['birdseye_view'] = birdseye_view

        #     # Step 4: Detect chess pieces
        #     logger.info("Step 4: Detecting chess pieces...")
        #     if self.yolo_model and birdseye_view is not None:
        #         try:
        #             yolo_results = self.yolo_model.predict(
        #                 source=birdseye_view, 
        #                 imgsz=self.homography_transformer.output_size, 
        #                 conf=0.35, 
        #                 verbose=False
        #             )
                    
        #             detected_pieces = []
        #             for r in yolo_results:
        #                 for *xyxy, conf, cls in r.boxes.data:
        #                     class_id = int(cls)
        #                     if class_id < len(self.piece_names):
        #                         class_name = self.piece_names[class_id]
        #                         x_center = (xyxy[0] + xyxy[2]) / 2 / birdseye_view.shape[1]
        #                         y_center = (xyxy[1] + xyxy[3]) / 2 / birdseye_view.shape[0]
        #                         detected_pieces.append((class_name, x_center.item(), y_center.item()))
                    
        #             results['piece_detections'] = detected_pieces
        #             logger.info(f"Detected {len(detected_pieces)} pieces")

        #         except Exception as e:
        #             results['error_message'] = f"YOLO piece detection failed: {e}"
        #             logger.error(results['error_message'])

        #     # Step 5: Generate FEN string
        #     logger.info("Step 5: Generating FEN string...")
        #     if results['piece_detections']:
        #         # Convert piece detections to FEN format
        #         fen_string = self._generate_fen_from_detections(results['piece_detections'])
        #         results['fen'] = fen_string
        #     else:
        #         results['fen'] = '8/8/8/8/8/8/8/8'  # Empty board

        #     results['success'] = True
        #     logger.info(f"Processing complete! Generated FEN: {results['fen']}")
        #     return results

        # except Exception as e:
        #     results['error_message'] = f"Processing failed: {e}"
        #     logger.error(results['error_message'])
        #     return results

    def _generate_fen_from_detections(self, detections: List[Tuple[str, float, float]]) -> str:
        """
        Generate FEN string from piece detections.
        
        Args:
            detections: List of (class_name, x_norm, y_norm) tuples
            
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
        for class_name, x_norm, y_norm in detections:
            if class_name in piece_map:
                # Convert normalized coordinates to board coordinates
                col = int(x_norm * 8)
                row = int(y_norm * 8)
                
                # Ensure coordinates are within bounds
                col = max(0, min(7, col))
                row = max(0, min(7, row))
                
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
