import streamlit as st
import traceback
import sys
import os

st.title("MediaPipe Diagnostic Tool")

st.write(f"Python Version: {sys.version}")
st.write(f"Current Directory: {os.getcwd()}")

try:
    st.write("Attempting to import mediapipe...")
    import mediapipe as mp
    st.success("Successfully imported mediapipe!")
    
    st.write("Attempting to load MediaPipe C++ bindings...")
    from mediapipe.tasks.python.core import mediapipe_c_bindings
    
    # Try to load the library and catch the exact OSError
    try:
        raw_lib = mediapipe_c_bindings.load_shared_library([])
        st.success("Successfully loaded MediaPipe C++ shared library!")
    except OSError as os_err:
        st.error("OSError caught during ctypes.CDLL load:")
        st.write(os_err)
        st.exception(os_err)
        
except Exception as e:
    st.error("Exception caught:")
    st.exception(e)
    st.code(traceback.format_exc())
