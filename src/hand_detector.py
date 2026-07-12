"""Hand landmark detector using MediaPipe.

Supports both legacy solutions API and modern tasks API as fallback,
providing seamless compatibility with Python 3.13.
"""

import os
import urllib.request
from typing import Dict, List, Tuple, Any, Optional
import cv2
import mediapipe as mp
from src.config import DEFAULT_MAX_HANDS, DEFAULT_DETECTION_CONFIDENCE, DEFAULT_TRACKING_CONFIDENCE, COLOR_PALETTE
from src.utils import normalize_coordinates


class HandDetector:
    """A wrapper class for MediaPipe's hand tracking pipeline supporting both APIs."""
    
    # Hand connection joints definition
    HAND_CONNECTIONS = [
        # Thumb
        (0, 1), (1, 2), (2, 3), (3, 4),
        # Index Finger
        (5, 6), (6, 7), (7, 8),
        # Middle Finger
        (9, 10), (10, 11), (11, 12),
        # Ring Finger
        (13, 14), (14, 15), (15, 16),
        # Pinky Finger
        (17, 18), (18, 19), (19, 20),
        # Palm connections
        (0, 5), (5, 9), (9, 13), (13, 17), (17, 0)
    ]

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = DEFAULT_MAX_HANDS,
        min_detection_confidence: float = DEFAULT_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = DEFAULT_TRACKING_CONFIDENCE
    ):
        """Initialize the hand detector.
        
        Args:
            static_image_mode: If True, treats inputs as individual images.
            max_num_hands: Maximum number of hands to detect.
            min_detection_confidence: Minimum detection confidence score.
            min_tracking_confidence: Minimum tracking confidence score.
        """
        # Determine API version
        self.use_legacy = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
        self.results = None
        
        if self.use_legacy:
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=static_image_mode,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
        else:
            # Import modern Tasks API submodules
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            # Safe paths configuration
            model_dir = "models"
            self.model_path = os.path.join(model_dir, "hand_landmarker.task")
            
            # Download hand_landmarker.task model if missing
            if not os.path.exists(self.model_path):
                os.makedirs(model_dir, exist_ok=True)
                url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
                print(f"Downloading MediaPipe Hand Landmarker model file to {self.model_path}...")
                urllib.request.urlretrieve(url, self.model_path)
                
            base_options = python.BaseOptions(model_asset_path=self.model_path)
            
            # Setup detector configurations
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_tracking_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
            self.detector = vision.HandLandmarker.create_from_options(options)

    def process(self, frame_bgr: cv2.Mat) -> None:
        """Process the image frame to detect hands.
        
        Args:
            frame_bgr: OpenCV BGR frame matrix.
        """
        # Downscale the frame to accelerate inference
        h, w = frame_bgr.shape[:2]
        target_w = 320
        target_h = int(h * (target_w / w))
        small_frame = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        
        frame_rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        
        if self.use_legacy:
            self.results = self.hands.process(frame_rgb)
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            self.results = self.detector.detect(mp_image)

    def get_hands(self, frame_width: int, frame_height: int) -> List[Dict[str, Any]]:
        """Extract landmarks, pixel coordinates, handedness and bounding boxes.
        
        Args:
            frame_width: Pixel width of the video frame.
            frame_height: Pixel height of the video frame.
            
        Returns:
            A list of hand dictionaries.
        """
        hands_list = []
        
        if self.use_legacy:
            if self.results and self.results.multi_hand_landmarks:
                for hand_idx, hand_landmarks in enumerate(self.results.multi_hand_landmarks):
                    handedness = self.results.multi_handedness[hand_idx].classification[0]
                    hand_label = handedness.label
                    hand_score = handedness.score

                    norm_lms = []
                    pixel_lms = []
                    x_coords = []
                    y_coords = []
                    
                    for lm in hand_landmarks.landmark:
                        norm_lms.append((lm.x, lm.y, lm.z))
                        px_x, px_y = normalize_coordinates(lm.x, lm.y, frame_width, frame_height)
                        pixel_lms.append((px_x, px_y))
                        x_coords.append(px_x)
                        y_coords.append(px_y)
                    
                    xmin, xmax = min(x_coords), max(x_coords)
                    ymin, ymax = min(y_coords), max(y_coords)
                    padding = 20
                    
                    bbox = (
                        max(0, xmin - padding),
                        max(0, ymin - padding),
                        min(frame_width - 1, xmax + padding),
                        min(frame_height - 1, ymax + padding)
                    )

                    hands_list.append({
                        "landmarks": norm_lms,
                        "pixel_landmarks": pixel_lms,
                        "handedness": hand_label,
                        "bbox": bbox,
                        "score": hand_score
                    })
        else:
            # Modern tasks API results structure
            if self.results and hasattr(self.results, 'hand_landmarks') and self.results.hand_landmarks:
                for hand_idx, hand_landmarks in enumerate(self.results.hand_landmarks):
                    # Get Handedness category
                    handedness_info = self.results.handedness[hand_idx][0]
                    # Capitalize so that the labels are consistent ("Left" / "Right")
                    hand_label = handedness_info.category_name
                    if hand_label in ["left", "right"]:
                        hand_label = hand_label.capitalize()
                    hand_score = handedness_info.score

                    norm_lms = []
                    pixel_lms = []
                    x_coords = []
                    y_coords = []
                    
                    for lm in hand_landmarks:
                        norm_lms.append((lm.x, lm.y, lm.z))
                        px_x, px_y = normalize_coordinates(lm.x, lm.y, frame_width, frame_height)
                        pixel_lms.append((px_x, px_y))
                        x_coords.append(px_x)
                        y_coords.append(px_y)
                    
                    xmin, xmax = min(x_coords), max(x_coords)
                    ymin, ymax = min(y_coords), max(y_coords)
                    padding = 20
                    
                    bbox = (
                        max(0, xmin - padding),
                        max(0, ymin - padding),
                        min(frame_width - 1, xmax + padding),
                        min(frame_height - 1, ymax + padding)
                    )

                    hands_list.append({
                        "landmarks": norm_lms,
                        "pixel_landmarks": pixel_lms,
                        "handedness": hand_label,
                        "bbox": bbox,
                        "score": hand_score
                    })
                    
        return hands_list

    def draw_landmarks(self, frame_bgr: cv2.Mat, hands_list: List[Dict[str, Any]]) -> cv2.Mat:
        """Draw hand landmarks, lines and bounding boxes with modern glowing styles.
        
        Args:
            frame_bgr: OpenCV BGR frame matrix.
            hands_list: List of dictionaries returned by get_hands().
            
        Returns:
            The modified frame BGR matrix with drawings overlaid.
        """
        output_frame = frame_bgr.copy()
        
        node_color = COLOR_PALETTE["LANDMARK_NODE_BGR"]
        conn_color = COLOR_PALETTE["LANDMARK_CONN_BGR"]
        box_color = COLOR_PALETTE["BOX_COLOR_BGR"]
        text_color = COLOR_PALETTE["TEXT_COLOR_BGR"]

        for hand in hands_list:
            pixel_lms = hand["pixel_landmarks"]
            bbox = hand["bbox"]
            handedness = hand["handedness"]

            # 1. Draw Bounding Box
            cv2.rectangle(
                output_frame, 
                (bbox[0], bbox[1]), 
                (bbox[2], bbox[3]), 
                box_color, 
                2
            )
            
            # Label background banner
            label_text = f"{handedness} Hand ({int(hand['score']*100)}%)"
            (text_w, text_h), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                output_frame,
                (bbox[0], bbox[1] - text_h - 10),
                (bbox[0] + text_w + 10, bbox[1]),
                box_color,
                -1
            )
            cv2.putText(
                output_frame,
                label_text,
                (bbox[0] + 5, bbox[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                text_color,
                1,
                cv2.LINE_AA
            )

            # 2. Draw Connections
            for start_idx, end_idx in self.HAND_CONNECTIONS:
                if start_idx < len(pixel_lms) and end_idx < len(pixel_lms):
                    pt1 = pixel_lms[start_idx]
                    pt2 = pixel_lms[end_idx]
                    # Double-layered connection line
                    cv2.line(output_frame, pt1, pt2, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.line(output_frame, pt1, pt2, conn_color, 2, cv2.LINE_AA)

            # 3. Draw Landmark Joints
            for idx, pt in enumerate(pixel_lms):
                radius = 6 if idx in [0, 4, 8, 12, 16, 20] else 4
                cv2.circle(output_frame, pt, radius + 2, (0, 0, 0), -1)
                cv2.circle(output_frame, pt, radius, node_color, -1)
                
        return output_frame

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self.use_legacy:
            self.hands.close()
        else:
            if hasattr(self, 'detector'):
                self.detector.close()
