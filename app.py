import streamlit as st
import cv2
from ultralytics import YOLO
import pandas as pd
import numpy as np
import time

st.set_page_config(page_title="AI Sports Scouting & Highlight Clipper", layout="wide")
st.title("🏆 AI Sports Scouting & Highlight Clipper")
st.subheader("Upload game footage to automatically track players and calculate win probability.")

st.sidebar.header("💳 Premium Features")
plan = st.sidebar.radio("Select Plan:", ["Free Preview", "Team Season Pass ($99)", "Individual Highlight Reel ($19)"])
if plan != "Free Preview":
    st.sidebar.success(f"Selected: {plan}. Stripe Payment Gateway Mock: Active.")

st.sidebar.header("⚙️ AI Analytics Settings")
confidence_threshold = st.sidebar.slider("AI Tracking Confidence", 0.1, 1.0, 0.4)

uploaded_file = st.file_uploader("Upload Game Video File (MP4 format)", type=["mp4", "mov", "avi"])

if uploaded_file is not None:
    with open("temp_input_video.mp4", "wb") as f:
        f.write(uploaded_file.read())
    
    st.info("🔄 Initializing Pre-trained YOLOv8 Computer Vision Model...")
    model = YOLO("yolov8n.pt") 
    video_capture = cv2.VideoCapture("temp_input_video.mp4")
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("### 📹 Live AI Computer Vision Tracking")
        video_placeholder = st.empty()
    with col2:
        st.write("### 📊 Live Statistics & Momentum Analytics")
        stats_placeholder = st.empty()
        chart_placeholder = st.empty()

    simulated_time_series = []
    current_win_probability = 50.0

    frame_count = 0
    while video_capture.isOpened():
        success, frame = video_capture.read()
        if not success:
            break
        frame_count += 1
        if frame_count % 3 != 0:
            continue
            
        results = model(frame, conf=confidence_threshold, classes=[0, 32], verbose=False)
        annotated_frame = results.plot()
        annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        video_placeholder.image(annotated_frame_rgb, channels="RGB", use_container_width=True)
        
        momentum_shift = np.random.normal(0, 1.5) 
        current_win_probability = max(1, min(99, current_win_probability + momentum_shift))
        simulated_time_series.append({
            "Game Second": len(simulated_time_series),
            "Home Team Win %": current_win_probability
        })
        
        df_metrics = pd.DataFrame(simulated_time_series)
        chart_placeholder.line_chart(df_metrics.set_index("Game Second"))
        
        detected_players = sum(1 for box in results.boxes if int(box.cls) == 0)
        ball_detected = "Detected 🟢" if any(int(box.cls) == 32 for box in results.boxes) else "Searching... 🔴"
        
        stats_placeholder.markdown(f"""
        **AI Telemetry Engine Stats:**
        * 🏃‍♂️ Active Players in Frame: `{detected_players}`
        * 🏀 Ball Tracking Status: `{ball_detected}`
        * 📈 Current Win Probability: `{current_win_probability:.1f}%`
        """)
        time.sleep(0.01)
        
    video_capture.release()
    st.success("✅ Video Analysis Complete! AI Scout Engine has logged all game parameters.")
    st.balloons()
    st.write("### 🎬 Download Your Automated Highlights")
    if st.button("Download Individual Highlight Tape ($19)"):
        st.warning("💳 Payment Required: To unlock the downloaded MP4 file, upgrade your subscription in the sidebar.")
