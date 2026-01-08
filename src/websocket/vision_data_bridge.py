#!/usr/bin/env python3
"""
Vision Data Bridge
Handles data exchange between the vision pipeline (run.py) and the WebSocket bridge.
This allows the web interface to display real-time vision data.
"""

import json
import time
import threading
from pathlib import Path
from typing import Dict, Any, Optional
import cv2
import base64
import numpy as np

class VisionDataBridge:
    """Bridge between vision pipeline and WebSocket server."""
    
    def __init__(self, data_dir: str = "vision_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Vision data files
        self.frame_data_file = self.data_dir / "latest_frame.json"
        self.camera_feed_file = self.data_dir / "camera_feed.jpg"
        self.detected_pieces_file = self.data_dir / "detected_pieces.json"
        self.board_corners_file = self.data_dir / "board_corners.json"
        
        # Data cache
        self.latest_frame_data = None
        self.latest_camera_feed = None
        self.latest_detected_pieces = []
        self.latest_board_corners = None
        
        # Thread safety
        self.lock = threading.Lock()
    
    def save_frame_data(self, frame_data: Dict[str, Any]):
        """Save frame data from vision pipeline."""
        try:
            with self.lock:
                self.latest_frame_data = frame_data
                with open(self.frame_data_file, 'w') as f:
                    json.dump(frame_data, f)
        except Exception as e:
            print(f"Error saving frame data: {e}")
    
    def save_camera_feed(self, frame: np.ndarray):
        """Save camera feed image."""
        try:
            with self.lock:
                # Resize frame for web display
                height, width = frame.shape[:2]
                max_size = 400
                if width > height:
                    new_width = max_size
                    new_height = int(height * max_size / width)
                else:
                    new_height = max_size
                    new_width = int(width * max_size / height)
                
                resized_frame = cv2.resize(frame, (new_width, new_height))
                cv2.imwrite(str(self.camera_feed_file), resized_frame)
                
                # Also save as base64 for web display
                _, buffer = cv2.imencode('.jpg', resized_frame)
                self.latest_camera_feed = base64.b64encode(buffer).decode('utf-8')
                
        except Exception as e:
            print(f"Error saving camera feed: {e}")
    
    def save_detected_pieces(self, pieces: list):
        """Save detected pieces data."""
        try:
            with self.lock:
                self.latest_detected_pieces = pieces
                with open(self.detected_pieces_file, 'w') as f:
                    json.dump(pieces, f)
        except Exception as e:
            print(f"Error saving detected pieces: {e}")
    
    def save_board_corners(self, corners: list):
        """Save board corners data."""
        try:
            with self.lock:
                self.latest_board_corners = corners
                with open(self.board_corners_file, 'w') as f:
                    json.dump(corners, f)
        except Exception as e:
            print(f"Error saving board corners: {e}")
    
    def get_latest_frame_data(self) -> Optional[Dict[str, Any]]:
        """Get latest frame data."""
        try:
            with self.lock:
                if self.frame_data_file.exists():
                    with open(self.frame_data_file, 'r') as f:
                        return json.load(f)
                return None
        except Exception as e:
            print(f"Error reading frame data: {e}")
            return None
    
    def get_camera_feed_base64(self) -> Optional[str]:
        """Get camera feed as base64 string."""
        try:
            with self.lock:
                if self.camera_feed_file.exists():
                    with open(self.camera_feed_file, 'rb') as f:
                        return base64.b64encode(f.read()).decode('utf-8')
                return None
        except Exception as e:
            print(f"Error reading camera feed: {e}")
            return None
    
    def get_detected_pieces(self) -> list:
        """Get detected pieces data."""
        try:
            with self.lock:
                if self.detected_pieces_file.exists():
                    with open(self.detected_pieces_file, 'r') as f:
                        return json.load(f)
                return []
        except Exception as e:
            print(f"Error reading detected pieces: {e}")
            return []
    
    def get_board_corners(self) -> Optional[list]:
        """Get board corners data."""
        try:
            with self.lock:
                if self.board_corners_file.exists():
                    with open(self.board_corners_file, 'r') as f:
                        return json.load(f)
                return None
        except Exception as e:
            print(f"Error reading board corners: {e}")
            return None

# Global instance
vision_bridge = VisionDataBridge()







