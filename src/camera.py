"""Webcam controller module.

Manages OpenCV VideoCapture bindings, resolution configurations,
and safe release of camera hardware devices.
"""

import logging
from typing import Tuple, Optional
import cv2
from src.config import DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT


class VideoCamera:
    """Safely opens, configures, reads, and closes a physical webcam device."""

    def __init__(self, device_id: int = 0):
        """Initialize the video camera.
        
        Args:
            device_id: System index of the camera. Usually 0 for default.
        """
        self.device_id = device_id
        self.cap: Optional[cv2.VideoCapture] = None
        self.logger = logging.getLogger(__name__)

    def start(self, width: int = DEFAULT_FRAME_WIDTH, height: int = DEFAULT_FRAME_HEIGHT) -> bool:
        """Open the camera hardware interface and configure resolution.
        
        Args:
            width: Target resolution width in pixels.
            height: Target resolution height in pixels.
            
        Returns:
            True if camera started successfully, False otherwise.
        """
        try:
            self.cap = cv2.VideoCapture(self.device_id)
            if not self.cap.isOpened():
                self.logger.error("Could not open video device.")
                self.cap = None
                return False

            # Set resolution properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            
            # Confirm set values
            actual_w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            actual_h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            self.logger.info(f"Camera opened with resolution: {actual_w}x{actual_h}")
            return True
            
        except Exception as e:
            self.logger.exception(f"Exception raised while opening camera device {self.device_id}: {e}")
            self.cap = None
            return False

    def read_frame(self) -> Tuple[bool, Optional[cv2.Mat]]:
        """Capture a single frame from the camera stream.
        
        Returns:
            A tuple of (success_boolean, frame_matrix_or_None).
        """
        if self.cap is None or not self.cap.isOpened():
            self.logger.warning("Camera read requested, but camera is not active.")
            return False, None
            
        try:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                self.logger.warning("Failed to grab camera frame.")
                return False, None
            return True, frame
        except Exception as e:
            self.logger.error(f"Error during frame capture: {e}")
            return False, None

    def release(self) -> None:
        """Safely release the camera device connection."""
        if self.cap is not None:
            try:
                self.cap.release()
                self.logger.info("Camera resources released successfully.")
            except Exception as e:
                self.logger.error(f"Error releasing camera: {e}")
            finally:
                self.cap = None
