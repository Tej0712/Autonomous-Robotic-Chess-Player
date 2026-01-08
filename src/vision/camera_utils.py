import cv2
import platform
import os
import logging

logger = logging.getLogger(__name__)

def initialize_camera_robust(camera_id=0):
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

