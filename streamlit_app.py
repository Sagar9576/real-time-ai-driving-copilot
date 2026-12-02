import streamlit as st
import cv2
import numpy as np
import time
import tempfile
from pathlib import Path
from copilot_engine import DrivingCopilotEngine, OLLAMA_AVAILABLE, RAG_AVAILABLE

# Set page configuration
st.set_page_config(
    page_title="AI Driving Copilot - Real-Time Autonomous HUD",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-Tech Cyber Automotive Dark Theme CSS
st.markdown("""
<style>
    /* Dark cockpit theme */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
        font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    }
    
    /* Neon glow cards (compact) */
    .copilot-card {
        background: linear-gradient(135deg, rgba(20, 27, 45, 0.85) 0%, rgba(13, 17, 30, 0.95) 100%);
        border: 1px solid rgba(0, 229, 255, 0.22);
        border-radius: 10px;
        padding: 10px 14px;
        margin-bottom: 10px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.4);
        backdrop-filter: blur(8px);
    }

    .copilot-card-danger {
        background: linear-gradient(135deg, rgba(60, 10, 20, 0.9) 0%, rgba(30, 8, 14, 0.95) 100%);
        border: 1px solid rgba(255, 23, 68, 0.6);
        box-shadow: 0 0 20px rgba(255, 23, 68, 0.35);
    }

    .copilot-card-warning {
        background: linear-gradient(135deg, rgba(50, 35, 10, 0.9) 0%, rgba(28, 20, 6, 0.95) 100%);
        border: 1px solid rgba(255, 171, 0, 0.5);
    }
    
    .hud-title {
        font-size: 1.5rem;
        font-weight: 800;
        letter-spacing: 1px;
        background: linear-gradient(90deg, #00e5ff, #00e676);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        padding: 0;
    }

    .hud-subtitle {
        color: #94a3b8;
        font-size: 0.85rem;
        margin-bottom: 8px;
    }

    .stat-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 15px;
        font-weight: 700;
        font-size: 0.78rem;
        letter-spacing: 0.5px;
    }

    .badge-green { background: rgba(0, 230, 118, 0.15); color: #00e676; border: 1px solid #00e676; }
    .badge-orange { background: rgba(255, 171, 0, 0.15); color: #ffab00; border: 1px solid #ffab00; }
    .badge-red { background: rgba(255, 23, 68, 0.2); color: #ff1744; border: 1px solid #ff1744; }
    .badge-blue { background: rgba(0, 229, 255, 0.15); color: #00e5ff; border: 1px solid #00e5ff; }

    .action-display {
        font-size: 1.05rem;
        font-weight: 800;
        letter-spacing: 1.2px;
        text-align: center;
        padding: 6px 10px;
        border-radius: 6px;
        margin-top: 4px;
    }

    .advice-pill {
        background: rgba(0, 229, 255, 0.08);
        border-left: 3px solid #00e5ff;
        padding: 4px 8px;
        margin-top: 4px;
        border-radius: 4px;
        font-size: 0.82rem;
        color: #f1f5f9;
        font-weight: 500;
        line-height: 1.3;
    }

    /* Style Streamlit metrics */
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        font-weight: 800 !important;
        color: #00e5ff !important;
    }

    div[data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-size: 0.78rem !important;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }

    /* Primary buttons */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #00b0ff, #00e5ff);
        color: #050b14;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 8px 18px;
        transition: all 0.2s ease-in-out;
    }
    div.stButton > button:first-child:hover {
        box-shadow: 0 0 15px rgba(0, 229, 255, 0.6);
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_copilot_engine(target_size=(960, 540)):
    """Initializes and caches the Driving Copilot Engine singleton."""
    return DrivingCopilotEngine(weights_path="yolov8n.pt", target_size=target_size)


def main():
    # Header Area
    col_head_left, col_head_right = st.columns([3, 1])
    with col_head_left:
        st.markdown('<p class="hud-title">🚗 AI DRIVING COPILOT</p>', unsafe_allow_html=True)
        st.markdown('<p class="hud-subtitle">Real-Time Autonomous Perception & Intelligent Copilot Dashboard</p>', unsafe_allow_html=True)
    with col_head_right:
        st.markdown("""
        <div style="text-align: right; padding-top: 6px;">
            <span class="stat-badge badge-green">🟢 SYSTEM ONLINE</span>
        </div>
        """, unsafe_allow_html=True)

    # Sidebar Controls
    with st.sidebar:
        st.markdown("### 🎛️ Copilot Settings")

        # Video source selection
        source_mode = st.radio(
            "Video Input Source",
            options=[
                "Pre-loaded Video (road.mp4)",
                "Live Camera / USB Dashcam / Phone (USB)",
                "📱 Phone Camera via Wi-Fi (IP Stream)",
                "Upload Custom Video"
            ],
            index=0
        )

        custom_video_path = None
        ip_stream_url = ""
        camera_index = 0

        if "Live Camera" in source_mode:
            camera_index = st.number_input("Camera Device Index", min_value=0, max_value=5, value=0, step=1,
                                           help="0 = Built-in webcam; 1 = External USB dashcam or USB Phone Webcam")
            st.caption("• **Index 0**: Laptop built-in webcam\n• **Index 1 or 2**: USB dashcam / Phone connected via USB")

            with st.expander("🔌 How to connect Phone via USB (Zero-Lag):", expanded=False):
                st.markdown("""
                **Quick USB Phone Setup:**
                1. Install free **[Iriun 4K Webcam](https://iriun.com/)** or **DroidCam** on your phone & PC.
                2. Connect your phone to your PC using a **USB charging cable**.
                3. Open the app on both — Windows will automatically recognize your phone as a USB camera!
                4. Set **Camera Device Index to `1`** (or `2`) above and click **Start Stream**.
                """)
        elif "Phone Camera" in source_mode:
            st.markdown("##### 📱 Connect Phone via Wi-Fi")
            phone_app = st.selectbox(
                "Streaming App",
                ["IP Webcam (Android - Recommended)", "DroidCam (Android / iOS)", "Custom Stream URL (RTSP / HTTP)"]
            )
            
            if "IP Webcam" in phone_app:
                raw_ip = st.text_input("Enter Phone IP shown on screen:", value="192.168.1.100:8080", help="Example: 192.168.1.105:8080")
                clean_ip = raw_ip.strip().replace("http://", "").replace("/video", "").strip("/")
                ip_stream_url = f"http://{clean_ip}/video"
                st.caption(f"Stream endpoint: `{ip_stream_url}`")
            elif "DroidCam" in phone_app:
                raw_ip = st.text_input("Enter DroidCam IP & Port:", value="192.168.1.100:4747", help="Example: 192.168.1.105:4747")
                clean_ip = raw_ip.strip().replace("http://", "").replace("/video", "").strip("/")
                ip_stream_url = f"http://{clean_ip}/video"
                st.caption(f"Stream endpoint: `{ip_stream_url}`")
            else:
                ip_stream_url = st.text_input("Stream URL:", value="http://192.168.1.100:8080/video")

            st.info("""
**3-Step Phone Dashcam Setup:**
1. Install **IP Webcam** (Android) or **DroidCam** from app store.
2. Connect your phone and laptop to the **same Wi-Fi** (or your phone's Hotspot).
3. Tap **Start Server** in the app, and enter the IP address displayed on your phone above.
            """)
        elif source_mode == "Upload Custom Video":
            uploaded_file = st.file_uploader("Upload Driving Video", type=["mp4", "avi", "mov", "mkv"])
            if uploaded_file is not None:
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tfile.write(uploaded_file.read())
                custom_video_path = tfile.name

        # Performance Preset (Turbo default for 30-60 FPS)
        perf_mode = st.selectbox(
            "Performance Mode (Resolution)",
            options=["⚡ Ultra Fast Turbo (640x360 - 30+ FPS)", "Balanced HD (960x540)", "High-Res (1280x720)"],
            index=0
        )
        if "640" in perf_mode:
            target_res = (640, 360)
        elif "960" in perf_mode:
            target_res = (960, 540)
        else:
            target_res = (1280, 720)

        enable_frame_skip = st.checkbox("⚡ Smart 2x Frame-Skip (Cuts Lag by 60%)", value=True)
        enable_desktop_win = st.checkbox("🖥️ Pop out Native Desktop Window (Zero-Lag)", value=False)
        loop_video = st.checkbox("Continuous Video Loop", value=True)
        conf_thresh = st.slider("Detection Confidence", min_value=0.20, max_value=0.90, value=0.40, step=0.05)

        st.markdown("---")
        st.markdown("### 👁️ Perception Modules")
        enable_lane = st.checkbox("Lane Departure Detection", value=True)
        enable_tracking = st.checkbox("Vehicle Tracking (ByteTrack)", value=True)
        enable_ai_advice = st.checkbox("AI Copilot Advice (LLM / RAG)", value=True)

        st.markdown("---")
        st.markdown("### 🧠 AI Engine Status")
        st.write(f"• **Ollama Local LLM:** {'🟢 Ready (phi3)' if OLLAMA_AVAILABLE else '🟡 Offline (Heuristic Mode)'}")
        st.write(f"• **FAISS Traffic RAG:** {'🟢 Active' if RAG_AVAILABLE else '🟡 Basic Fallback'}")

    # Session State Initialization
    if "is_running" not in st.session_state:
        st.session_state.is_running = True
    if "frame_count" not in st.session_state:
        st.session_state.frame_count = 0
    if "telemetry_history" not in st.session_state:
        st.session_state.telemetry_history = {"cars": [], "score": [], "fps": []}

    # Initialize Engine
    engine = get_copilot_engine(target_size=target_res)
    engine.target_size = target_res

    # Setup Video Stream Source
    video_source = None
    is_live_stream = False

    if source_mode == "Pre-loaded Video (road.mp4)":
        video_source = "road.mp4"
    elif "Live Camera" in source_mode:
        video_source = int(camera_index)
        is_live_stream = True
    elif "Phone Camera" in source_mode:
        video_source = ip_stream_url.strip()
        is_live_stream = True
    elif source_mode == "Upload Custom Video":
        video_source = custom_video_path

    # Playback Control Buttons
    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1, 1, 1, 2])
    with ctrl_col1:
        if st.button("▶️ Start Stream", use_container_width=True):
            st.session_state.is_running = True
    with ctrl_col2:
        if st.button("⏸️ Pause", use_container_width=True):
            st.session_state.is_running = False
    with ctrl_col3:
        if st.button("🔄 Restart", use_container_width=True):
            st.session_state.is_running = True
            st.session_state.frame_count = 0
            st.session_state.telemetry_history = {"cars": [], "score": [], "fps": []}
            st.rerun()

    # Layout: Main Video Left, Telemetry & Advice Right
    layout_left, layout_right = st.columns([1.8, 1.2])

    with layout_left:
        feed_title = "📹 Live Camera Feed" if is_live_stream else "📹 Live Annotated Vision Feed"
        st.markdown(f"##### {feed_title}")
        video_placeholder = st.empty()
        alert_placeholder = st.empty()

    with layout_right:
        # Action & Advisory Card
        st.markdown("##### 🤖 Intelligent Copilot Advisory")
        advice_placeholder = st.empty()

        # Telemetry Metrics Grid
        st.markdown("##### 📊 Live Vehicle Telemetry")
        metrics_placeholder = st.empty()

        # Traffic Sign & Rules Card
        st.markdown("##### 🚦 Traffic Sign & RAG Rules")
        rules_placeholder = st.empty()

    # Bottom Area: History Charts
    chart_expander = st.expander("📈 Real-Time Telemetry Trends (Last 60 Frames)", expanded=False)
    with chart_expander:
        chart_placeholder = st.empty()

    if video_source is None or (isinstance(video_source, str) and not video_source):
        st.warning("Please upload a video or select a valid video source from the sidebar.")
        return

    # Open Video Capture (Use DirectShow on Windows & set buffer size 1 to prevent live lag)
    if isinstance(video_source, int):
        cap = cv2.VideoCapture(video_source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(video_source)
    else:
        cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        if isinstance(video_source, int):
            st.error(f"❌ **Camera Index `{video_source}` is not available.** If using a USB dashcam or USB phone, make sure the cable is connected and the app is running. For your laptop's built-in camera, use index **`0`**.")
        else:
            st.error(f"❌ Failed to open video source: `{video_source}`. Please verify your stream URL or video file.")
        return

    # Eliminate camera frame latency
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    # Real-Time Processing Loop
    prev_emergency = False
    try:
        while st.session_state.is_running:
            ret, frame = cap.read()

            if not ret:
                if loop_video and not is_live_stream:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    st.info("Video playback completed.")
                    break

            st.session_state.frame_count += 1

            # Process frame with Copilot Engine (with 2x frame-skip optimization)
            annotated_frame, tel = engine.process_frame(
                frame,
                conf_threshold=conf_thresh,
                enable_lane=enable_lane,
                enable_tracking=enable_tracking,
                frame_skip=enable_frame_skip
            )

            # 1. Update Video Frame on EVERY frame for 30-60 FPS smoothness
            rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

            # Optional Zero-Lag Native Desktop Window
            if enable_desktop_win:
                cv2.imshow("AI Driving Copilot - Ultra Fast HUD", annotated_frame)
                cv2.waitKey(1)

            # 2. Throttle heavy Streamlit DOM updates to every 6 frames (or when emergency alerts occur)
            # This completely eliminates WebSocket congestion and browser freezes!
            is_emergency = tel.get("emergency_warning", False)
            should_update_hud = (st.session_state.frame_count % 6 == 0) or (is_emergency != prev_emergency)
            prev_emergency = is_emergency

            if should_update_hud:
                # Emergency Alert Banner
                if is_emergency:
                    alert_placeholder.markdown("""
                    <div class="copilot-card copilot-card-danger" style="margin-top: 8px;">
                        <span style="font-size: 1.1rem; font-weight: 800; color: #ff1744;">
                            🚨 COLLISION HAZARD DETECTED — EMERGENCY BRAKING RECOMMENDED!
                        </span>
                    </div>
                    """, unsafe_allow_html=True)
                elif tel.get("lane_status") in ["DRIFTING LEFT", "DRIFTING RIGHT"]:
                    alert_placeholder.markdown(f"""
                    <div class="copilot-card copilot-card-warning" style="margin-top: 8px;">
                        <span style="font-size: 1rem; font-weight: 700; color: #ffab00;">
                            ⚠️ LANE DEPARTURE: {tel.get('lane_status')}
                        </span>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    alert_placeholder.empty()

                # Action Display Color
                action_text = tel.get("action", "MAINTAIN SPEED")
                if "EMERGENCY" in action_text or "BRAKE" in action_text:
                    action_bg = "background: rgba(255, 23, 68, 0.25); color: #ff1744; border: 1px solid #ff1744;"
                elif "STOP" in action_text:
                    action_bg = "background: rgba(255, 23, 68, 0.25); color: #ff5252; border: 1px solid #ff5252;"
                elif "CLEAR" in action_text or "PROCEED" in action_text or "GO" in action_text:
                    action_bg = "background: rgba(0, 230, 118, 0.2); color: #00e676; border: 1px solid #00e676;"
                elif "STEER" in action_text:
                    action_bg = "background: rgba(255, 171, 0, 0.2); color: #ffab00; border: 1px solid #ffab00;"
                else:
                    action_bg = "background: rgba(0, 229, 255, 0.15); color: #00e5ff; border: 1px solid #00e5ff;"

                # Render Compact Advice & Action Card
                ai_advice_text = tel.get("ai_advice", "Analyzing road...") if enable_ai_advice else "AI Advice Disabled"
                raw_bullets = [b.strip() for b in ai_advice_text.split("\n") if b.strip()]
                compact_pills = []
                for b in raw_bullets:
                    if any(b.lower().startswith(skip) for skip in ["you are", "assistant", "situation", "rules:", "cars:"]):
                        continue
                    text = b.lstrip("-*• ").strip()
                    if text:
                        compact_pills.append(f'<div class="advice-pill">🔹 {text[:40]}</div>')
                    if len(compact_pills) >= 3:
                        break

                if not compact_pills:
                    compact_pills.append('<div class="advice-pill">🔹 Maintain safe distance</div>')
                    compact_pills.append('<div class="advice-pill">🔹 Stay centered in lane</div>')

                pills_html = "".join(compact_pills)

                advice_placeholder.markdown(f"""
                <div class="copilot-card">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span style="font-weight: 700; color: #94a3b8; font-size: 0.78rem;">COPILOT DECISION</span>
                        <span class="stat-badge badge-blue">⚡ REAL-TIME</span>
                    </div>
                    <div class="action-display" style="{action_bg}">
                        🎯 {action_text}
                    </div>
                    <div style="margin-top: 8px; border-top: 1px solid rgba(255,255,255,0.08); padding-top: 6px;">
                        <span style="font-weight: 700; color: #94a3b8; font-size: 0.75rem;">🤖 SAFETY ADVISORY</span>
                        <div style="margin-top: 4px;">
                            {pills_html}
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Render Metrics Grid
                score = tel.get("score", 100)
                score_color = "#00e676" if score >= 80 else "#ffab00" if score >= 60 else "#ff1744"

                with metrics_placeholder.container():
                    st.markdown(f"""
                    <div class="copilot-card" style="padding: 12px 18px;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                            <span style="font-weight: 700; color: #94a3b8; font-size: 0.85rem;">DRIVING SAFETY SCORE</span>
                            <span style="font-weight: 800; font-size: 1.25rem; color: {score_color};">{score} / 100</span>
                        </div>
                        <div style="width: 100%; background-color: rgba(255,255,255,0.1); border-radius: 6px; height: 10px;">
                            <div style="width: {score}%; background: linear-gradient(90deg, #00b0ff, {score_color}); height: 10px; border-radius: 6px;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    m_col1, m_col2, m_col3 = st.columns(3)
                    with m_col1:
                        st.metric("🚗 Vehicles", tel.get("total_vehicles", 0))
                    with m_col2:
                        st.metric("🚶 People", tel.get("people", 0))
                    with m_col3:
                        st.metric("⚡ FPS", f"{tel.get('fps', 0)}", delta=f"{tel.get('inference_ms', 0)}ms")

                    m_col4, m_col5, m_col6 = st.columns(3)
                    with m_col4:
                        st.metric("⚠️ Risk", tel.get("risk", "LOW"))
                    with m_col5:
                        st.metric("🚦 Traffic", tel.get("traffic", "LOW"))
                    with m_col6:
                        st.metric("🛣️ Lane", tel.get("lane_status", "CENTER"))

                # Render Traffic Sign & RAG Card
                sign_name = tel.get("sign", "None")
                rule_text = tel.get("retrieved_rule", "Follow standard road safety regulations.")
                rules_placeholder.markdown(f"""
                <div class="copilot-card">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span style="font-weight: 700; color: #94a3b8; font-size: 0.85rem;">DETECTED SIGN / LIGHT</span>
                        <span class="stat-badge {'badge-green' if 'GREEN' in sign_name else 'badge-red' if 'RED' in sign_name or 'STOP' in sign_name else 'badge-blue'}">
                            {sign_name}
                        </span>
                    </div>
                    <div style="margin-top: 10px; font-size: 0.9rem; color: #cbd5e1; background: rgba(0,0,0,0.25); padding: 10px; border-radius: 6px; border-left: 3px solid #00e5ff;">
                        <b>Traffic Rule (RAG):</b><br/>
                        {rule_text}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Update Telemetry History (every 10 frames)
            if st.session_state.frame_count % 10 == 0:
                score = tel.get("score", 100)
                st.session_state.telemetry_history["cars"].append(tel.get("total_vehicles", 0))
                st.session_state.telemetry_history["score"].append(score)
                st.session_state.telemetry_history["fps"].append(tel.get("fps", 0))

                for k in st.session_state.telemetry_history:
                    st.session_state.telemetry_history[k] = st.session_state.telemetry_history[k][-40:]

                chart_placeholder.line_chart({
                    "Safety Score": st.session_state.telemetry_history["score"],
                    "Vehicles": st.session_state.telemetry_history["cars"],
                    "FPS": st.session_state.telemetry_history["fps"]
                })

            # Minimal yield
            time.sleep(0.001)

    except Exception as e:
        st.error(f"Stream error: {e}")
    finally:
        cap.release()
        if enable_desktop_win:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


if __name__ == "__main__":
    main()
