"""Unit tests for the GestureRecognizer class."""

import unittest
from typing import List, Tuple
from src.gesture_recognition import GestureRecognizer


class TestGestureRecognizer(unittest.TestCase):
    """Verifies that the geometric rule-based classification matches all gestures."""

    def setUp(self):
        """Set up testing instances."""
        self.recognizer = GestureRecognizer()

    def _generate_mock_hand(
        self,
        thumb_ext: bool,
        index_ext: bool,
        middle_ext: bool,
        ring_ext: bool,
        pinky_ext: bool,
        ok_touching: bool = False,
        thumb_up: bool = False
    ) -> List[Tuple[float, float, float]]:
        """Helper to generate a mock hand landmark list (21 points).
        
        Uses an upright hand orientation (pointing in -y direction) with wrist at (0, 0, 0)
        and middle MCP at (0.0, -0.4, 0.0) giving a hand scale of 0.4.
        """
        landmarks = [(0.0, 0.0, 0.0)] * 21
        
        # Wrist
        landmarks[0] = (0.0, 0.0, 0.0)
        
        # Base MCP joints (to define scale and skeleton structure)
        landmarks[1] = (-0.05, -0.1, 0.0)  # Thumb CMC
        landmarks[2] = (-0.1, -0.2, 0.0)   # Thumb MCP
        landmarks[5] = (-0.1, -0.4, 0.0)   # Index MCP
        landmarks[9] = (0.0, -0.4, 0.0)    # Middle MCP
        landmarks[13] = (0.1, -0.4, 0.0)   # Ring MCP
        landmarks[17] = (0.2, -0.4, 0.0)   # Pinky MCP

        # Configure Index finger
        if index_ext:
            landmarks[6] = (-0.1, -0.5, 0.0)  # PIP
            landmarks[7] = (-0.1, -0.6, 0.0)  # DIP
            landmarks[8] = (-0.1, -0.7, 0.0)  # TIP (dist wrist-tip = 0.707 > wrist-pip = 0.51)
        else:
            landmarks[6] = (-0.1, -0.5, 0.0)  # PIP
            landmarks[7] = (-0.1, -0.4, 0.0)  # DIP
            landmarks[8] = (-0.1, -0.3, 0.0)  # TIP (dist wrist-tip = 0.316 < wrist-pip = 0.51)

        # Configure Middle finger
        if middle_ext:
            landmarks[10] = (0.0, -0.5, 0.0)  # PIP
            landmarks[11] = (0.0, -0.6, 0.0)  # DIP
            landmarks[12] = (0.0, -0.7, 0.0)  # TIP
        else:
            landmarks[10] = (0.0, -0.5, 0.0)
            landmarks[11] = (0.0, -0.4, 0.0)
            landmarks[12] = (0.0, -0.3, 0.0)

        # Configure Ring finger
        if ring_ext:
            landmarks[14] = (0.1, -0.5, 0.0)  # PIP
            landmarks[15] = (0.1, -0.6, 0.0)  # DIP
            landmarks[16] = (0.1, -0.7, 0.0)  # TIP
        else:
            landmarks[14] = (0.1, -0.5, 0.0)
            landmarks[15] = (0.1, -0.4, 0.0)
            landmarks[16] = (0.1, -0.3, 0.0)

        # Configure Pinky finger
        if pinky_ext:
            landmarks[18] = (0.2, -0.5, 0.0)  # PIP
            landmarks[19] = (0.2, -0.6, 0.0)  # DIP
            landmarks[20] = (0.2, -0.7, 0.0)  # TIP
        else:
            landmarks[18] = (0.2, -0.5, 0.0)
            landmarks[19] = (0.2, -0.4, 0.0)
            landmarks[20] = (0.2, -0.3, 0.0)

        # Configure Thumb finger
        if ok_touching:
            # Thumb tip is close to Index tip (8)
            landmarks[3] = (-0.1, -0.55, 0.0)  # IP
            landmarks[4] = (-0.1, -0.68, 0.0)  # TIP (close to index tip (-0.1, -0.7))
        elif thumb_up:
            # Thumb extended pointing up (y of tip is small)
            landmarks[3] = (-0.2, -0.35, 0.0)
            landmarks[4] = (-0.25, -0.5, 0.0)  # Tip points up and out
        elif thumb_ext:
            # Extended horizontally
            landmarks[3] = (-0.2, -0.2, 0.0)   # IP
            landmarks[4] = (-0.3, -0.2, 0.0)   # TIP (far from index MCP (-0.1, -0.4))
        else:
            # Folded (tucked against index)
            landmarks[3] = (-0.1, -0.25, 0.0)  # IP
            landmarks[4] = (-0.08, -0.3, 0.0)  # TIP (close to index MCP (-0.1, -0.4))

        return landmarks

    def test_open_palm(self):
        """Test recognition of an Open Palm gesture."""
        hand = self._generate_mock_hand(
            thumb_ext=True, index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=True
        )
        gesture, confidence = self.recognizer.recognize(hand)
        self.assertEqual(gesture, "Open Palm")
        self.assertGreaterEqual(confidence, 0.5)

    def test_closed_fist(self):
        """Test recognition of a Closed Fist gesture."""
        hand = self._generate_mock_hand(
            thumb_ext=False, index_ext=False, middle_ext=False, ring_ext=False, pinky_ext=False
        )
        gesture, confidence = self.recognizer.recognize(hand)
        self.assertEqual(gesture, "Closed Fist")
        self.assertGreaterEqual(confidence, 0.5)

    def test_thumbs_up(self):
        """Test recognition of a Thumbs Up gesture."""
        hand = self._generate_mock_hand(
            thumb_ext=True, index_ext=False, middle_ext=False, ring_ext=False, pinky_ext=False,
            thumb_up=True
        )
        gesture, confidence = self.recognizer.recognize(hand)
        self.assertEqual(gesture, "Thumbs Up")
        self.assertGreaterEqual(confidence, 0.5)

    def test_peace_sign(self):
        """Test recognition of a Peace Sign gesture."""
        hand = self._generate_mock_hand(
            thumb_ext=False, index_ext=True, middle_ext=True, ring_ext=False, pinky_ext=False
        )
        gesture, confidence = self.recognizer.recognize(hand)
        self.assertEqual(gesture, "Peace Sign")
        self.assertGreaterEqual(confidence, 0.5)

    def test_ok_sign(self):
        """Test recognition of an OK Sign gesture."""
        # Index tip and thumb tip touch, others extended
        hand = self._generate_mock_hand(
            thumb_ext=False, index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=True,
            ok_touching=True
        )
        gesture, confidence = self.recognizer.recognize(hand)
        self.assertEqual(gesture, "OK Sign")
        self.assertGreaterEqual(confidence, 0.5)

    def test_unknown_gesture(self):
        """Test that random finger combinations return Unknown."""
        # E.g. only pinky and index extended
        hand = self._generate_mock_hand(
            thumb_ext=False, index_ext=True, middle_ext=False, ring_ext=False, pinky_ext=True
        )
        gesture, confidence = self.recognizer.recognize(hand)
        self.assertEqual(gesture, "Unknown")
        self.assertEqual(confidence, 0.0)


if __name__ == '__main__':
    unittest.main()
