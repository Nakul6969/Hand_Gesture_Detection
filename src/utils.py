"""Utility helper functions for the Hand Gesture Recognition application.

Includes distance calculators, FPS counters, and drawing helper functions.
"""

import math
import time
from typing import Tuple, Dict, Any


class FPSCounter:
    """A high-accuracy real-time FPS counter."""
    
    def __init__(self, smoothing: float = 0.9):
        """Initialize the FPS counter.
        
        Args:
            smoothing: Exponential smoothing factor (0.0 to 1.0).
                       Higher value means smoother FPS readings.
        """
        self.smoothing = smoothing
        self.prev_time = time.time()
        self.fps = 0.0
        self.initialized = False

    def update(self) -> float:
        """Update and return the running FPS."""
        curr_time = time.time()
        time_diff = curr_time - self.prev_time
        self.prev_time = curr_time
        
        if time_diff <= 0:
            return self.fps
            
        instant_fps = 1.0 / time_diff
        
        if not self.initialized:
            self.fps = instant_fps
            self.initialized = True
        else:
            # Apply exponential smoothing
            self.fps = (self.fps * self.smoothing) + (instant_fps * (1.0 - self.smoothing))
            
        return self.fps

    def get_fps(self) -> float:
        """Return the current smoothed FPS value."""
        return self.fps


def calculate_distance(pt1: Tuple[float, float, float], pt2: Tuple[float, float, float]) -> float:
    """Calculate the Euclidean distance between two 3D or 2D coordinates.
    
    Args:
        pt1: The first point coordinate (x, y, z) or (x, y).
        pt2: The second point coordinate (x, y, z) or (x, y).
        
    Returns:
        The Euclidean distance as a float.
    """
    z1 = pt1[2] if len(pt1) > 2 else 0.0
    z2 = pt2[2] if len(pt2) > 2 else 0.0
    
    return math.sqrt(
        (pt1[0] - pt2[0]) ** 2 +
        (pt1[1] - pt2[1]) ** 2 +
        (z1 - z2) ** 2
    )


def normalize_coordinates(x: float, y: float, width: int, height: int) -> Tuple[int, int]:
    """Convert normalized landmarks coordinates (0.0 to 1.0) into pixel coordinates.
    
    Args:
        x: Normalized x coordinate.
        y: Normalized y coordinate.
        width: Frame width in pixels.
        height: Frame height in pixels.
        
    Returns:
        A tuple of (pixel_x, pixel_y).
    """
    pixel_x = min(int(x * width), width - 1)
    pixel_y = min(int(y * height), height - 1)
    return pixel_x, pixel_y
