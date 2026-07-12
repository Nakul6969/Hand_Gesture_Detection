"""Main Streamlit Application.

Provides a real-time web interface for hand gesture recognition, supporting
live webcam streams (WebRTC for cloud, OpenCV fallback for local),
image uploads, and video uploads.
Classy black and white theme, optimized for mobile screens.
"""

import time
import os
import tempfile
import threading
import numpy as np
import streamlit as st
import cv2
from PIL import Image

# Import source components
from src.config import PAGE_TITLE, PAGE_ICON, GESTURES, COLOR_PALETTE
from src.camera import VideoCamera
from src.hand_detector import HandDetector
from src.gesture_recognition import GestureRecognizer
from src.utils import FPSCounter

# Safely import streamlit_webrtc for WebRTC streaming (supports local and cloud deployment)
try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
    import av
    webrtc_available = True
    
    class VideoProcessor:
        """Processes real-time video frames from WebRTC background threads."""
        
        def __init__(self, detector, recognizer, show_landmarks):
            self.detector = detector
            self.recognizer = recognizer
            self.show_landmarks = show_landmarks
            self.gesture_name = "No Hand Detected"
            self.confidence = 0.0
            self.g_emoji = "💤"
            self.fps = 0.0
            self.lock = threading.Lock()
            self.fps_counter = FPSCounter()

        def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
            # Convert WebRTC video frame to OpenCV BGR format
            img = frame.to_ndarray(format="bgr24")
            
            # Mirror the frame horizontally for natural user interaction
            img = cv2.flip(img, 1)
            f_h, f_w, _ = img.shape
            
            # Run MediaPipe Hands
            self.detector.process(img)
            hands = self.detector.get_hands(f_w, f_h)
            
            current_gesture = "No Hand Detected"
            confidence = 0.0
            g_emoji = "💤"
            
            if len(hands) > 0:
                primary_hand = hands[0]
                landmarks = primary_hand["landmarks"]
                handedness = primary_hand["handedness"]
                
                # INVERT HANDEDNESS FOR DISPLAY (Since the camera frame is mirrored)
                handedness = "Left" if handedness == "Right" else "Right"
                
                current_gesture, confidence = self.recognizer.recognize(landmarks, handedness)
                if current_gesture in GESTURES:
                    g_emoji = GESTURES[current_gesture]["emoji"]
                else:
                    g_emoji = "❓"
                    
                # Overlay landmarks if requested
                if self.show_landmarks:
                    img = self.detector.draw_landmarks(img, hands)
                    
            current_fps = self.fps_counter.update()
            
            # Update telemetry values safely across threads
            with self.lock:
                self.gesture_name = current_gesture
                self.confidence = confidence
                self.g_emoji = g_emoji
                self.fps = current_fps
                
            return av.VideoFrame.from_ndarray(img, format="bgr24")
            
except ImportError:
    webrtc_available = False

# 1. Page Config - Optimized for mobile: centered layout and collapsed sidebar by default
st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout="centered",
    initial_sidebar_state="collapsed"
)

# 2. Inject Custom Premium Black & White CSS Styles
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Playfair+Display:ital,wght@0,600;0,700;1,400&display=swap');
    
    /* Core Typography & Layout */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {{
        font-family: 'Inter', sans-serif;
        background-color: #000000;
        color: #ffffff;
    }}
    
    /* Custom Header Styling (Editorial Black & White Serif) */
    .classy-header {{
        font-family: 'Playfair Display', serif;
        color: #ffffff;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.1rem;
        letter-spacing: -0.01em;
        text-transform: uppercase;
        text-align: center;
    }}
    
    .subtitle {{
        font-family: 'Inter', sans-serif;
        color: #777777;
        font-size: 0.85rem;
        text-align: center;
        margin-bottom: 1.5rem;
        text-transform: uppercase;
        letter-spacing: 0.15em;
        font-weight: 400;
    }}
    
    /* Mobile-first responsive Grid for Telemetry Cards */
    .stats-grid {{
        display: grid;
        grid-template-columns: 1fr; /* 1 column on mobile screens */
        gap: 12px;
        margin-bottom: 20px;
    }}
    
    @media (min-width: 580px) {{
        .stats-grid {{
            grid-template-columns: 1fr 1fr 1fr; /* 3 columns on tablet/desktop */
        }}
    }}
    
    /* Minimalist Classy Cards */
    .telemetry-card {{
        background-color: #0a0a0a;
        border-radius: 4px;
        padding: 1rem;
        border: 1px solid #1a1a1a;
        text-align: center;
        transition: border-color 0.3s ease;
    }}
    
    .telemetry-card:hover {{
        border-color: #ffffff;
    }}
    
    .telemetry-label {{
        font-size: 0.7rem;
        color: #777777;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-weight: 600;
        margin-bottom: 0.4rem;
        display: block;
    }}
    
    .telemetry-value {{
        font-size: 1.5rem;
        font-weight: 600;
        margin: 0;
        color: #ffffff;
    }}
    
    /* Centered Camera/File Status Indicator */
    .status-wrapper {{
        display: flex;
        justify-content: center;
        margin-bottom: 1.2rem;
    }}
    
    .status-container {{
        display: inline-flex;
        align-items: center;
        background-color: #0a0a0a;
        padding: 0.4rem 0.8rem;
        border-radius: 4px;
        border: 1px solid #1a1a1a;
    }}
    
    .status-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 8px;
        display: inline-block;
    }}
    
    .status-active {{
        background-color: #ffffff;
        box-shadow: 0 0 10px #ffffff;
        animation: pulse-glow-white 1.5s infinite alternate;
    }}
    
    .status-inactive {{
        background-color: #333333;
        box-shadow: none;
    }}
    
    .status-text {{
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #888888;
    }}
    
    /* Pulsing Animation */
    @keyframes pulse-glow-white {{
        0% {{
            transform: scale(0.9);
            opacity: 0.5;
        }}
        100% {{
            transform: scale(1.1);
            opacity: 1;
        }}
    }}
    
    /* Elegant Button Overrides (Classy Outlines & Solid White) */
    .stButton > button {{
        border-radius: 4px !important;
        border: 1px solid #ffffff !important;
        background-color: #000000 !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        letter-spacing: 0.1em !important;
        text-transform: uppercase !important;
        font-size: 0.8rem !important;
        padding: 0.5rem 1rem !important;
        transition: all 0.3s ease !important;
        margin-bottom: 8px !important;
    }}
    
    .stButton > button:hover {{
        background-color: #ffffff !important;
        color: #000000 !important;
    }}
    
    .stButton > button[kind="primary"] {{
        background-color: #ffffff !important;
        color: #000000 !important;
    }}
    
    .stButton > button[kind="primary"]:hover {{
        background-color: #000000 !important;
        color: #ffffff !important;
    }}
    
    /* Styled Sidebar Cards */
    .sidebar-card {{
        background-color: #050505;
        border-radius: 4px;
        padding: 0.8rem;
        border: 1px solid #111111;
        margin-bottom: 1rem;
    }}
    
    .sidebar-gesture-row {{
        display: flex;
        align-items: center;
        margin-bottom: 0.5rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #111111;
    }}
    
    .sidebar-gesture-row:last-child {{
        border-bottom: none;
        margin-bottom: 0;
        padding-bottom: 0;
    }}
    
    .sidebar-emoji {{
        font-size: 1.2rem;
        margin-right: 10px;
    }}
    
    .sidebar-name {{
        font-weight: 600;
        font-size: 0.85rem;
        color: #ffffff;
    }}
    
    /* Streamlit layout override padding */
    .block-container {{
        padding-top: 2rem !important;
        padding-bottom: 2rem !important;
        max-width: 580px !important; /* Forces narrow mobile-screen feel */
    }}
    
    /* Mode Selector styles */
    div[data-testid="stRadio"] > label {{
        display: none !important;
    }}
    div[data-testid="stRadio"] > div {{
        flex-direction: row !important;
        justify-content: center !important;
        gap: 10px !important;
        margin-bottom: 1.5rem !important;
    }}
    div[data-testid="stRadio"] label[data-testid="stWidgetLabel"] {{
        display: none !important;
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# 3. Session State Initializations
if "camera_running" not in st.session_state:
    st.session_state.camera_running = False

# Callbacks for starting/stopping OpenCV webcam
def start_camera_callback():
    st.session_state.camera_running = True

def stop_camera_callback():
    st.session_state.camera_running = False


# 4. Sidebar Layout (Collapsible, holds advanced settings)
with st.sidebar:
    # Logo placement
    logo_path = os.path.join("assets", "logo.png")
    if os.path.exists(logo_path):
        try:
            logo_img = Image.open(logo_path)
            st.image(logo_img, width=100)
        except Exception:
            pass
            
    st.markdown("### AI Gesture Dashboard")
    st.markdown("---")
    
    # 4.1 Camera & Detection Settings
    st.markdown("### ⚙️ Engine Settings")
    
    confidence_slider = st.slider(
        "Landmark Detection Confidence",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="MediaPipe detection model threshold."
    )
    
    tracking_slider = st.slider(
        "Landmark Tracking Confidence",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="MediaPipe landmark tracking persistence threshold."
    )
    
    show_landmarks = st.toggle(
        "Draw Landmarking Overlay",
        value=True,
        help="Toggle drawing bones and joint nodes over hands."
    )
    
    st.markdown("---")
    
    # 4.2 Supported Gestures Display
    st.markdown("### 🔮 Supported Gestures")
    gesture_list_html = ""
    for g_name, g_meta in GESTURES.items():
        gesture_list_html += f"""
        <div class="sidebar-gesture-row">
            <span class="sidebar-emoji">{g_meta['emoji']}</span>
            <div>
                <div class="sidebar-name">{g_name}</div>
                <div style="font-size: 0.7rem; color: #666666;">{g_meta['description']}</div>
            </div>
        </div>
        """
        
    st.markdown(
        f"""
        <div class="sidebar-card">
            {gesture_list_html}
        </div>
        """,
        unsafe_allow_html=True
    )
    
    st.markdown("---")
    
    # 4.3 Tech Stack & About
    st.markdown("### 📚 Project Metadata")
    st.markdown(
        """
        <div class="sidebar-card" style="font-size: 0.75rem; line-height: 1.4; color: #666666;">
            <strong>Frameworks:</strong> Streamlit, MediaPipe, OpenCV, NumPy, WebRTC<br>
            <strong>Version:</strong> v1.1.0 (WebRTC Engine)<br>
            <strong>Execution:</strong> Cloud Web / Local Webcam
        </div>
        """,
        unsafe_allow_html=True
    )


# 5. Main Panel Layout (Optimized for Mobile Screens)
# Header with classy serif title
st.markdown('<div class="classy-header">Gesture Control</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Hand tracking & classification</div>', unsafe_allow_html=True)

# Input Mode Selector at the top
app_mode = st.radio(
    "Select Input Mode",
    options=["Upload Image", "Upload Video", "Live Webcam"],
    index=2 # Default to Live Webcam
)

# Initialize MediaPipe wrapper safely (shared across modes)
detector = None
mediapipe_error = None

try:
    detector = HandDetector(
        min_detection_confidence=confidence_slider,
        min_tracking_confidence=tracking_slider
    )
except Exception as e:
    mediapipe_error = e

recognizer = GestureRecognizer()

# Pre-allocating dashboard containers
frame_placeholder = st.empty()
stats_placeholder = st.empty()

# Halt execution gracefully if MediaPipe failed to load
if mediapipe_error is not None:
    st.error("⚠️ System Dependency Error")
    st.markdown(
        f"""
        <div class="sidebar-card" style="color: #ff5555; border: 1px solid #ff5555; font-size: 0.85rem; line-height: 1.5; padding: 1rem; border-radius: 4px;">
            <strong>Details:</strong> <code>{str(mediapipe_error)}</code><br><br>
            <strong>Why this happens:</strong><br>
            MediaPipe's C++ bindings require graphics libraries (like OpenGL) which are currently missing on the host server. We have added the packages to <code>packages.txt</code>, but Streamlit Cloud might be using a cached container from your previous run.<br><br>
            <strong>How to Fix:</strong><br>
            1. Click the <strong>Manage app</strong> button in the bottom-right corner of this page.<br>
            2. Click the <strong>three dots (...)</strong> at the top of the terminal logs console.<br>
            3. Click <strong>Reboot app</strong> to force a clean rebuild with the new packages.
        </div>
        """,
        unsafe_allow_html=True
    )
    st.stop()


# --- MODE 1: UPLOAD IMAGE ---
if app_mode == "Upload Image":
    st.session_state.camera_running = False
    
    uploaded_file = st.file_uploader("Upload a Photo", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        frame = np.array(img)
        
        if frame.shape[-1] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
        f_h, f_w, _ = frame.shape
        
        detector.process(frame)
        hands = detector.get_hands(f_w, f_h)
        
        current_gesture = "No Hand Detected"
        confidence = 0.0
        g_emoji = "💤"
        
        if len(hands) > 0:
            primary_hand = hands[0]
            landmarks = primary_hand["landmarks"]
            handedness = primary_hand["handedness"]
            
            current_gesture, confidence = recognizer.recognize(landmarks, handedness)
            if current_gesture in GESTURES:
                g_emoji = GESTURES[current_gesture]["emoji"]
            else:
                g_emoji = "❓"
                
            if show_landmarks:
                frame = detector.draw_landmarks(frame, hands)
                
        _, jpeg_buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_placeholder.image(jpeg_buffer.tobytes(), use_container_width=True)
        
        stats_html = f"""
        <div class="stats-grid">
            <div class="telemetry-card">
                <span class="telemetry-label">Gesture Detected</span>
                <h2 class="telemetry-value">{g_emoji} {current_gesture}</h2>
            </div>
            <div class="telemetry-card">
                <span class="telemetry-label">Confidence</span>
                <h2 class="telemetry-value">{confidence:.1%}</h2>
            </div>
            <div class="telemetry-card">
                <span class="telemetry-label">Resolution</span>
                <h2 class="telemetry-value">{f_w}x{f_h}</h2>
            </div>
        </div>
        """
        stats_placeholder.markdown(stats_html, unsafe_allow_html=True)
    else:
        banner_path = os.path.join("assets", "banner.jpg")
        if os.path.exists(banner_path):
            try:
                banner_img = Image.open(banner_path)
                frame_placeholder.image(banner_img, use_container_width=True)
            except Exception:
                pass


# --- MODE 2: UPLOAD VIDEO ---
elif app_mode == "Upload Video":
    st.session_state.camera_running = False
    
    uploaded_file = st.file_uploader("Upload a Video file", type=["mp4", "mov", "avi"])
    
    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_file.read())
        tfile.close()
        
        cap = cv2.VideoCapture(tfile.name)
        fps_counter = FPSCounter()
        frame_count = 0
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                    
                frame_count += 1
                f_h, f_w, _ = frame.shape
                
                detector.process(frame)
                hands = detector.get_hands(f_w, f_h)
                
                current_gesture = "No Hand Detected"
                confidence = 0.0
                g_emoji = "💤"
                
                if len(hands) > 0:
                    primary_hand = hands[0]
                    landmarks = primary_hand["landmarks"]
                    handedness = primary_hand["handedness"]
                    
                    current_gesture, confidence = recognizer.recognize(landmarks, handedness)
                    if current_gesture in GESTURES:
                        g_emoji = GESTURES[current_gesture]["emoji"]
                    else:
                        g_emoji = "❓"
                        
                    if show_landmarks:
                        frame = detector.draw_landmarks(frame, hands)
                        
                current_fps = fps_counter.update()
                
                _, jpeg_buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                frame_placeholder.image(jpeg_buffer.tobytes(), use_container_width=True)
                
                if frame_count % 4 == 0 or frame_count == 1:
                    stats_html = f"""
                    <div class="stats-grid">
                        <div class="telemetry-card">
                            <span class="telemetry-label">Gesture Detected</span>
                            <h2 class="telemetry-value">{g_emoji} {current_gesture}</h2>
                        </div>
                        <div class="telemetry-card">
                            <span class="telemetry-label">Confidence</span>
                            <h2 class="telemetry-value">{confidence:.1%}</h2>
                        </div>
                        <div class="telemetry-card">
                            <span class="telemetry-label">Playback Speed</span>
                            <h2 class="telemetry-value">{current_fps:.1f} FPS</h2>
                        </div>
                    </div>
                    """
                    stats_placeholder.markdown(stats_html, unsafe_allow_html=True)
                    
                time.sleep(0.005)
        finally:
            cap.release()
            try:
                os.unlink(tfile.name)
            except Exception:
                pass
    else:
        banner_path = os.path.join("assets", "banner.jpg")
        if os.path.exists(banner_path):
            try:
                banner_img = Image.open(banner_path)
                frame_placeholder.image(banner_img, use_container_width=True)
            except Exception:
                pass


# --- MODE 3: LIVE WEBCAM (WebRTC on Web, OpenCV fallback for Local) ---
elif app_mode == "Live Webcam":
    # 3.1 WebRTC Streaming (Ideal for cloud deployment)
    if webrtc_available:
        # Hide the traditional start/stop buttons as WebRTC controls itself via browser interface
        RTC_CONFIGURATION = RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}]}
        )
        
        # Render the browser camera streamer widget
        ctx = webrtc_streamer(
            key="hand-gesture-recognition-webrtc",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            video_processor_factory=lambda: VideoProcessor(detector, recognizer, show_landmarks),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True
        )
        
        # In the main thread, dynamically update settings in the background thread processor
        if ctx.video_processor:
            # Sync parameters dynamically
            ctx.video_processor.detector = detector
            ctx.video_processor.show_landmarks = show_landmarks
            
            # Render live telemetry cards
            stats_empty = st.empty()
            while ctx.state.playing:
                with ctx.video_processor.lock:
                    g_name = ctx.video_processor.gesture_name
                    conf = ctx.video_processor.confidence
                    emoji = ctx.video_processor.g_emoji
                    fps = ctx.video_processor.fps
                    
                stats_html = f"""
                <div class="stats-grid">
                    <div class="telemetry-card">
                        <span class="telemetry-label">Gesture Detected</span>
                        <h2 class="telemetry-value">{emoji} {g_name}</h2>
                    </div>
                    <div class="telemetry-card">
                        <span class="telemetry-label">Confidence</span>
                        <h2 class="telemetry-value">{conf:.1%}</h2>
                    </div>
                    <div class="telemetry-card">
                        <span class="telemetry-label">Performance</span>
                        <h2 class="telemetry-value">{fps:.1f} FPS</h2>
                    </div>
                </div>
                """
                stats_empty.markdown(stats_html, unsafe_allow_html=True)
                time.sleep(0.1) # Refresh telemetry every 100ms
        else:
            # Offline State
            st.markdown(
                """
                <div class="stats-grid">
                    <div class="telemetry-card">
                        <span class="telemetry-label">Gesture Detected</span>
                        <h2 class="telemetry-value" style="color: #444444;">💤 Offline</h2>
                    </div>
                    <div class="telemetry-card">
                        <span class="telemetry-label">Confidence</span>
                        <h2 class="telemetry-value">0.0%</h2>
                    </div>
                    <div class="telemetry-card">
                        <span class="telemetry-label">Performance</span>
                        <h2 class="telemetry-value">0.0 FPS</h2>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
    # 3.2 OpenCV Webcam Stream (Fallback for local environment)
    else:
        # Camera Control Status Bar
        status_class = "status-active" if st.session_state.camera_running else "status-inactive"
        status_label = "Live Stream" if st.session_state.camera_running else "Offline"
        st.markdown(
            f"""
            <div class="status-wrapper">
                <div class="status-container">
                    <span class="status-dot {status_class}"></span>
                    <span class="status-text">{status_label}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Start / Stop Buttons
        if not st.session_state.camera_running:
            st.button(
                "Start Live Stream", 
                on_click=start_camera_callback, 
                use_container_width=True,
                type="primary"
            )
        else:
            st.button(
                "Terminate Stream", 
                on_click=stop_camera_callback, 
                use_container_width=True
            )

        st.markdown("<br>", unsafe_allow_html=True)

        if not st.session_state.camera_running:
            # Show introduction banner
            banner_path = os.path.join("assets", "banner.jpg")
            if os.path.exists(banner_path):
                try:
                    banner_img = Image.open(banner_path)
                    frame_placeholder.image(banner_img, use_container_width=True)
                except Exception:
                    pass

            with stats_placeholder.container():
                st.markdown(
                    """
                    <div class="stats-grid">
                        <div class="telemetry-card">
                            <span class="telemetry-label">Gesture Detected</span>
                            <h2 class="telemetry-value" style="color: #444444;">💤 Offline</h2>
                        </div>
                        <div class="telemetry-card">
                            <span class="telemetry-label">Confidence</span>
                            <h2 class="telemetry-value">0.0%</h2>
                        </div>
                        <div class="telemetry-card">
                            <span class="telemetry-label">Performance</span>
                            <h2 class="telemetry-value">0.0 FPS</h2>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        # Real-Time Webcam Loop
        if st.session_state.camera_running:
            camera = VideoCamera()
            if not camera.start():
                st.error("Failed to connect to webcam! Ensure your camera is connected and not occupied by another program.")
                st.session_state.camera_running = False
                st.rerun()

            fps_counter = FPSCounter()

            try:
                frame_count = 0
                while st.session_state.camera_running:
                    success, frame = camera.read_frame()
                    if not success or frame is None:
                        st.warning("Frame read timeout. Restarting connection...")
                        break

                    frame_count += 1

                    frame = cv2.flip(frame, 1)
                    f_h, f_w, _ = frame.shape

                    detector.process(frame)
                    hands = detector.get_hands(f_w, f_h)

                    current_gesture = "No Hand Detected"
                    confidence = 0.0
                    g_emoji = "💤"

                    if len(hands) > 0:
                        primary_hand = hands[0]
                        landmarks = primary_hand["landmarks"]
                        handedness = primary_hand["handedness"]

                        handedness = "Left" if handedness == "Right" else "Right"

                        current_gesture, confidence = recognizer.recognize(landmarks, handedness)
                        
                        if current_gesture in GESTURES:
                            g_emoji = GESTURES[current_gesture]["emoji"]
                        else:
                            g_emoji = "❓"

                        if show_landmarks:
                            frame = detector.draw_landmarks(frame, hands)

                    current_fps = fps_counter.update()

                    _, jpeg_buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    frame_placeholder.image(jpeg_buffer.tobytes(), use_container_width=True)

                    if frame_count % 4 == 0 or frame_count == 1:
                        stats_html = f"""
                        <div class="stats-grid">
                            <div class="telemetry-card">
                                <span class="telemetry-label">Gesture Detected</span>
                                <h2 class="telemetry-value">{g_emoji} {current_gesture}</h2>
                            </div>
                            <div class="telemetry-card">
                                <span class="telemetry-label">Confidence</span>
                                <h2 class="telemetry-value">{confidence:.1%}</h2>
                            </div>
                            <div class="telemetry-card">
                                <span class="telemetry-label">Performance</span>
                                <h2 class="telemetry-value">{current_fps:.1f} FPS</h2>
                            </div>
                        </div>
                        """
                        stats_placeholder.markdown(stats_html, unsafe_allow_html=True)

                    time.sleep(0.005)

            except Exception as e:
                st.error(f"Engine Exception: {e}")
            finally:
                camera.release()
                detector.close()
