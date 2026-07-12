# Real-Time Hand Gesture Recognition using Streamlit, OpenCV & MediaPipe

A professional, production-ready, zero-latency computer vision web dashboard application. The system accesses the local webcam feed, tracks hand skeletal joint landmarks in real-time, and classifies gestures using robust geometric rules.

---

## 🔮 Supported Gestures

- **🖐️ Open Palm**: All 5 fingers extended.
- **✊ Closed Fist**: All fingers curled tightly.
- **👍 Thumbs Up**: Thumb extended and pointing upwards, other fingers folded.
- **✌️ Peace Sign**: Index and middle fingers extended, thumb and others folded.
- **👌 OK Sign**: Thumb tip and index tip touching to form a loop, others extended.

---

## 🚀 Key Features

- **Live Webcam Stream**: Captures video and handles mirrored camera configurations.
- **Multi-Hand Landmark Tracking**: Detects and tracks coordinates for one or two hands concurrently.
- **Modern AI Dashboard UI**: Crafted with a premium dark theme, sleek card structures, drop shadows, responsive layouts, and glowing status indicators.
- **Aesthetic Landmark Overlays**: Custom neon drawing configuration for joints and skeletal connections.
- **Real-Time Telemetry**: Live tracker metrics displaying recognized gestures, confidence ratios, and running FPS.
- **Engine Settings Sidebar**: Adjustable sliders for detection/tracking confidence and show/hide landmark toggles.
- **Robust Error Handling**: Handles camera disconnects or availability issues gracefully.
- **Modular Codebase**: Organized cleanly, following PEP8 guidelines, featuring unit tests and modular package files.

---

## 📂 Project Structure

```
Hand-Gesture-Recognition/
│
├── app.py                     # Main Streamlit Application UI & Control Loop
├── requirements.txt           # Python Package Dependencies
├── README.md                  # Complete Documentation
├── .gitignore                 # Files and Directories to Ignore
│
├── assets/
│   ├── logo.png               # AI Icon used in Sidebar
│   └── banner.jpg             # Header Banner for Introduction
│
├── models/
│   ├── gesture_model.pkl      # Pickled model metadata placeholder
│   └── labels.txt             # Text file mapping gesture classes
│
├── src/
│   ├── __init__.py            # Package Init
│   ├── camera.py              # Camera initialization and capture bindings
│   ├── hand_detector.py       # Wrapper for MediaPipe Hand tracking model
│   ├── gesture_recognition.py # Rule-based gesture classification logic
│   ├── utils.py               # Math, FPS and coordinate calculations
│   └── config.py              # Application settings and styling constants
│
├── data/
│   ├── gestures/              # Target folder for saving user records
│   └── samples/               # Target folder for sample images
│
├── screenshots/               # Folder for application preview captures
│
├── notebooks/
│   └── train_model.ipynb      # Machine Learning Model Training notebook (Scikit-Learn)
│
└── tests/
    ├── __init__.py            # Tests Init
    ├── test_detector.py       # Tests for Hand Detector operations
    └── test_gesture.py        # Tests for Gesture Recognition rules
```

---

## 🛠️ Installation

Ensure you have Python 3.8+ installed on your system.

1. Clone or copy the repository files.
2. Open your terminal in the project directory.
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🎮 How to Run

1. Start the Streamlit application:
   ```bash
   streamlit run app.py
   ```
2. The app will launch in your default web browser (typically at `http://localhost:8501`).
3. Set your preferred MediaPipe thresholds in the sidebar.
4. Click **🚀 Start Live Stream** to activate the webcam.
5. Place your hand in front of the camera to see hand landmarks and gesture telemetry.
6. Click **🛑 Terminate Stream** to release the webcam resource.

---

## 🧪 Running Unit Tests

Verify the integrity of detector modules and classification logic by executing:
```bash
python -m unittest discover tests
```

---

## 📈 Future Improvements

1. **Machine Learning Model**: Transition from the current rule-based classification to a Scikit-Learn classifier (like Random Forest or SVM) using landmarks coordinates, as structured in `notebooks/train_model.ipynb`.
2. **Gesture Recording Tool**: Build an automated UI utility inside the dashboard to capture landmark samples and export them as CSV/Numpy files for training custom gestures.
3. **Advanced Gestures**: Implement recognition for dynamic gestures (swipe, wave, pinch-scroll) by tracking landmark trajectories over sequential frames.

---

## 💻 Technologies Used

- **Python**: Core programming language.
- **Streamlit**: Web dashboard interface.
- **OpenCV**: Camera feed handling and pixel buffer drawing.
- **MediaPipe**: High-fidelity hand landmark detection and tracking model.
- **NumPy**: Fast array mathematical calculations.

---

## 📄 License

This project is licensed under the MIT License.
