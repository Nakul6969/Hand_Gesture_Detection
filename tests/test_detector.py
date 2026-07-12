"""Unit tests for the HandDetector class."""

import unittest
import numpy as np
import cv2
from src.hand_detector import HandDetector


class TestHandDetector(unittest.TestCase):
    """Verifies proper construction, image processing, and rendering of HandDetector."""

    def setUp(self):
        """Set up testing instances."""
        self.detector = HandDetector(
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def tearDown(self):
        """Release MediaPipe resources after tests."""
        self.detector.close()

    def test_detector_initialization(self):
        """Test if the MediaPipe hands wrapper initializes correctly."""
        if self.detector.use_legacy:
            self.assertIsNotNone(self.detector.mp_hands)
            self.assertIsNotNone(self.detector.hands)
        else:
            self.assertIsNotNone(self.detector.detector)

    def test_process_empty_frame(self):
        """Test if processing a solid black frame returns no detections and handles cleanly."""
        # 640x480 black BGR image
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Process frame
        self.detector.process(black_frame)
        hands = self.detector.get_hands(640, 480)
        
        # There should be no hands detected in a black screen
        self.assertEqual(len(hands), 0)

    def test_draw_landmarks_on_empty_list(self):
        """Test if drawing landmarks on empty hands list returns unmodified frame."""
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        drawn_frame = self.detector.draw_landmarks(black_frame, [])
        
        # The outputs should match exactly (no changes made)
        np.testing.assert_array_equal(black_frame, drawn_frame)


if __name__ == '__main__':
    unittest.main()
