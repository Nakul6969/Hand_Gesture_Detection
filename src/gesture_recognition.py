"""Rule-based hand gesture recognition engine.

Analyzes 21 3D hand landmarks coordinates to classify gestures
based on geometric properties such as joint distances and extension states.
"""

from typing import List, Tuple, Dict, Any, Optional
from src.utils import calculate_distance
from src.config import GESTURES


class GestureRecognizer:
    """Classifies hand gestures using geometric rules on MediaPipe landmarks."""

    def __init__(self, confidence_threshold: float = 0.5):
        """Initialize the gesture recognizer.
        
        Args:
            confidence_threshold: Minimum confidence to output a gesture.
        """
        self.confidence_threshold = confidence_threshold

    def recognize(
        self, 
        landmarks: List[Tuple[float, float, float]], 
        handedness: str = "Right"
    ) -> Tuple[str, float]:
        """Recognize hand gesture from 21 normalized landmarks.
        
        Args:
            landmarks: A list of 21 (x, y, z) coordinates.
            handedness: Handedness label ('Left' or 'Right').
            
        Returns:
            A tuple of (gesture_name, confidence).
            Returns ('Unknown', 0.0) if no gesture matches.
        """
        if len(landmarks) < 21:
            return "Unknown", 0.0

        # Calculate base scale of the hand (Wrist to Middle Finger MCP joint)
        # landmark 0: WRIST, landmark 9: MIDDLE_FINGER_MCP
        wrist = landmarks[0]
        middle_mcp = landmarks[9]
        hand_scale = calculate_distance(wrist, middle_mcp)
        if hand_scale < 0.001:
            hand_scale = 0.001

        # Check extension states for fingers:
        # A finger is extended if its TIP is further from the wrist than its PIP joint.
        # Index Finger: Tip (8), PIP (6), MCP (5)
        index_extended = calculate_distance(wrist, landmarks[8]) > calculate_distance(wrist, landmarks[6])
        
        # Middle Finger: Tip (12), PIP (10), MCP (9)
        middle_extended = calculate_distance(wrist, landmarks[12]) > calculate_distance(wrist, landmarks[10])
        
        # Ring Finger: Tip (16), PIP (14), MCP (13)
        ring_extended = calculate_distance(wrist, landmarks[16]) > calculate_distance(wrist, landmarks[14])
        
        # Pinky Finger: Tip (20), PIP (18), MCP (17)
        pinky_extended = calculate_distance(wrist, landmarks[20]) > calculate_distance(wrist, landmarks[18])

        # Thumb Finger: Tip (4), IP (3), MCP (2).
        # The thumb is extended if the tip is far from the base of the index finger (5).
        thumb_tip = landmarks[4]
        index_mcp = landmarks[5]
        dist_thumb_index_mcp = calculate_distance(thumb_tip, index_mcp)
        thumb_extended = dist_thumb_index_mcp > 0.40 * hand_scale

        # Calculate distances for specific gestures
        # OK Sign: Thumb tip (4) and Index tip (8) are close to each other
        dist_thumb_index_tips = calculate_distance(landmarks[4], landmarks[8])
        ok_tips_touching = dist_thumb_index_tips < 0.22 * hand_scale

        # --- Gesture Matching Rules ---

        # 1. OK Sign
        # Thumb and Index tip touch, while Middle, Ring, and Pinky are extended
        if ok_tips_touching and middle_extended and ring_extended and pinky_extended:
            # Confidence is higher the closer the tips are
            closeness = max(0.0, min(1.0, 1.0 - (dist_thumb_index_tips / (0.22 * hand_scale))))
            confidence = 0.75 + (closeness * 0.24)
            return "OK Sign", confidence

        # 2. Open Palm
        # All fingers including thumb are extended
        if index_extended and middle_extended and ring_extended and pinky_extended and thumb_extended:
            # Check spreading (average distance of tips)
            spread_dist = calculate_distance(landmarks[4], landmarks[20])
            spread_ratio = min(1.0, spread_dist / (1.5 * hand_scale))
            confidence = 0.80 + (spread_ratio * 0.19)
            return "Open Palm", confidence

        # 3. Closed Fist
        # All fingers are folded
        if not index_extended and not middle_extended and not ring_extended and not pinky_extended and not thumb_extended:
            # Verify thumb is tucked in
            tuck_closeness = min(1.0, (0.40 * hand_scale) / (dist_thumb_index_mcp + 0.001))
            confidence = 0.85 + (tuck_closeness * 0.14)
            return "Closed Fist", confidence

        # 4. Thumbs Up
        # Thumb is extended and pointing up, others are folded.
        # To verify pointing up: thumb tip y is less than thumb IP and MCP y.
        # Remember y increases downwards, so smaller y means higher.
        if thumb_extended and not index_extended and not middle_extended and not ring_extended and not pinky_extended:
            # Verify the thumb is pointing upwards relative to the wrist
            is_pointing_up = landmarks[4][1] < landmarks[2][1]
            if is_pointing_up:
                y_diff = landmarks[2][1] - landmarks[4][1]
                upward_ratio = min(1.0, y_diff / hand_scale)
                confidence = 0.80 + (upward_ratio * 0.19)
                return "Thumbs Up", confidence

        # 5. Peace Sign
        # Index and Middle are extended, Ring and Pinky are folded.
        # Thumb is folded (to avoid conflict with three-finger gestures)
        if index_extended and middle_extended and not ring_extended and not pinky_extended and not thumb_extended:
            # Verify index and middle are somewhat separated
            tips_dist = calculate_distance(landmarks[8], landmarks[12])
            sep_ratio = min(1.0, tips_dist / (0.6 * hand_scale))
            confidence = 0.80 + (sep_ratio * 0.19)
            return "Peace Sign", confidence

        return "Unknown", 0.0
