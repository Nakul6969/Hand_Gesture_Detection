"""Central configuration file for the Hand Gesture Recognition system.

This module defines all UI parameters, model defaults, color palettes,
and gesture definitions to ensure consistency across the codebase.
"""

from typing import Dict, Tuple

# Page configuration
PAGE_TITLE = "Real-Time Hand Gesture Recognition"
PAGE_ICON = "🖐️"
LAYOUT = "wide"

# Camera Settings
DEFAULT_FRAME_WIDTH = 640
DEFAULT_FRAME_HEIGHT = 480
DEFAULT_FPS = 30

# MediaPipe Defaults
DEFAULT_MAX_HANDS = 2
DEFAULT_DETECTION_CONFIDENCE = 0.50
DEFAULT_TRACKING_CONFIDENCE = 0.50

# Supported Gestures and Metadata
GESTURES: Dict[str, Dict[str, str]] = {
    "Open Palm": {
        "emoji": "🖐️",
        "description": "All 5 fingers extended.",
        "color": "#ffffff"  # White
    },
    "Closed Fist": {
        "emoji": "✊",
        "description": "All fingers folded into a fist.",
        "color": "#ffffff"  # White
    },
    "Thumbs Up": {
        "emoji": "👍",
        "description": "Thumb extended upwards, other fingers folded.",
        "color": "#ffffff"  # White
    },
    "Peace Sign": {
        "emoji": "✌️",
        "description": "Index and middle fingers extended, others folded.",
        "color": "#ffffff"  # White
    },
    "OK Sign": {
        "emoji": "👌",
        "description": "Thumb and index tips touching, others extended.",
        "color": "#ffffff"  # White
    }
}

# Drawing Colors (BGR format for OpenCV, RGB format for UI/Streamlit)
COLOR_PALETTE = {
    # OpenCV uses BGR
    "LANDMARK_NODE_BGR": (255, 255, 255),    # White for points
    "LANDMARK_CONN_BGR": (128, 128, 128),    # Gray for connections
    "TEXT_COLOR_BGR": (0, 0, 0),             # Black text on white label
    "BOX_COLOR_BGR": (255, 255, 255),        # White bounding box
    
    # Hex codes for CSS and Streamlit components
    "PRIMARY_HEX": "#ffffff",                # White
    "SECONDARY_HEX": "#888888",              # Muted Gray
    "BACKGROUND_HEX": "#000000",             # Pure Black
    "CARD_BG_HEX": "#0a0a0a",                # Dark Gray Card background
    "TEXT_HEX": "#ffffff"                    # Pure White Text
}
