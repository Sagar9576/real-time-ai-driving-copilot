<div align="center">

# 🚗 AI Driving Copilot — Real-Time Autonomous Dashboard

**A unified, low-latency autonomous perception & intelligent driving assistant built with YOLOv8, ByteTrack, OpenCV, FAISS RAG, Ollama (`phi3`), and Streamlit.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Real--Time_HUD-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-00FFFF?style=for-the-badge)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Ollama](https://img.shields.io/badge/Ollama-Phi--3_Local_LLM-000000?style=for-the-badge)](https://ollama.com/)

</div>

---

## 📸 Live Dashboard Preview

### 1. Real-Time Cockpit HUD & Lane Departure Alerts
Live annotated driving vision feed synchronized with real-time lane departure detection (`DRIFTING LEFT` → `STEER RIGHT`), compact LLM safety advisory pills, Driving Safety Score (`0–100`), live vehicle telemetry, and RAG-powered traffic rule lookups.

![AI Driving Copilot Main HUD](assets/dashboard_main.png)

### 2. Multi-Object Tracking & Live Telemetry Trends
Persistent **ByteTrack** vehicle tracking (`ID`, motion status, and estimated distance in meters) paired with real-time time-series charts monitoring **Safety Score**, **Vehicle Count**, and **FPS** across recent frames.

![Multi-Vehicle Tracking and Telemetry Trends](assets/dashboard_trends.png)

---

## ✨ Key Features

| Module | Capability |
| :--- | :--- |
| **👁️ Object Detection** | Real-time detection of `car`, `truck`, `bus`, `motorcycle`, `person`, `traffic light`, and `stop sign` using **YOLOv8n** (`384×384` multi-threaded CPU inference). |
| **🎯 Multi-Object Tracking** | **ByteTrack** persistent vehicle IDs with centroid motion analysis (`Approaching`, `Moving Away`, `Stable`) and inverse-area distance estimation (in meters). |
| **🛣️ Lane Departure Warning** | Adaptive ROI masking, Canny edge detection, and Hough Line Transform to detect `CENTER`, `DRIFTING LEFT`, and `DRIFTING RIGHT` states with instant HUD warnings. |
| **🚨 Emergency Collision Alert** | Real-time proximity checks for objects in the center driving corridor (`< 8m`) triggering high-visibility `EMERGENCY BRAKE` banners. |
| **🚦 Traffic Light Recognition** | Built-in HSV color segmentation (`RED`, `YELLOW`, `GREEN`) directly on detected traffic light crops—zero extra model weights required. |
| **📚 Traffic Rule RAG (FAISS)** | Semantic retrieval using **SentenceTransformers** (`all-MiniLM-L6-v2`) + **FAISS** matching detected signs/lights against `traffic_rules.txt`. |
| **🤖 Async AI Safety Advisor** | Non-blocking background daemon thread running local **Ollama (`phi3`)** with instant rule-based heuristic fallback so the video stream never freezes. |
| **📱 Live Camera & Dashcam Support** | Supports pre-loaded footage, laptop webcams, **USB dashcams / USB phone webcams (zero lag)**, **Wi-Fi phone IP streams**, and custom video uploads. |

---

## ⚡ Real-Time Architecture & Performance Optimizations

Engineered as a **single unified Streamlit application** for low-latency autonomous perception on standard CPU or GPU hardware:

- **Smart 2× Frame-Skipping**: Runs YOLO on alternating frames while persisting tracked overlays smoothly across frames, cutting CPU load by >50%.
- **Non-Blocking AI Thread**: Moves Ollama (`phi3`) queries off the main video loop onto a background queue/thread so video never freezes during LLM generation.
- **Bufferless Camera Capture (`CAP_PROP_BUFFERSIZE = 1` + DirectShow)**: Eliminates multi-second OpenCV webcam frame queues for instantaneous live feed latency.
- **Throttled HUD DOM Updates**: Refreshes video on **every frame** while throttling metric card re-renders to prevent browser WebSocket congestion.
- **Multi-Threaded Inference**: Configures PyTorch CPU threads with optimized `384×384` input tensors for smooth real-time streaming.

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/Sagar9576/real-time-ai-driving-copilot.git
cd real-time-ai-driving-copilot
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Optional for local LLM advice)* Install [Ollama](https://ollama.com/) and pull the `phi3` model:
```bash
ollama pull phi3
```
> **Note:** Even if Ollama is not running, the copilot automatically switches to its instant heuristic safety advisor with zero errors.

### 3. Launch the Real-Time Dashboard
```bash
python -m streamlit run streamlit_app.py
```
*On Windows, you can also double-click **`run_dashboard.bat`**.*

Then open your browser at 👉 **`http://localhost:8501`**

---

## 🎥 Using Live Video (Webcam, USB, & Smartphone Dashcam)

### Option A: Built-in Webcam or USB Dashcam
1. In the sidebar under **Video Input Source**, choose **`Live Camera / USB Dashcam / Phone (USB)`**.
2. Set **Camera Device Index**: `0` for built-in webcam, or `1` / `2` for an external USB camera.
3. Click **`▶️ Start Stream`**.

### Option B: Smartphone via USB Cable (Zero-Lag Car Dashcam)
1. Install **[Iriun 4K Webcam](https://iriun.com/)** or **[DroidCam](https://www.dev47apps.com/)** on both your phone and PC.
2. Connect your phone via USB cable and open the app on both devices.
3. Select **`Live Camera / USB Dashcam / Phone (USB)`**, set **Camera Device Index** to **`1`** (or `2`), and click **`▶️ Start Stream`**.

### Option C: Smartphone via Wi-Fi (Wireless Windshield Mount)
1. Install **[IP Webcam](https://play.google.com/store/apps/details?id=com.pas.webcam)** (Android) or **DroidCam** (Android/iOS).
2. Connect your phone and laptop to the same Wi-Fi (or your phone's hotspot) and tap **Start Server**.
3. Select **`📱 Phone Camera via Wi-Fi (IP Stream)`**, enter your phone's IP (e.g., `192.168.1.105:8080`), and click **`▶️ Start Stream`**.

### Option D: Standalone OpenCV Window (CLI)
```bash
# Default webcam (Index 0)
python copilot_v7_tracking.py 0

# Wireless phone stream
python copilot_v7_tracking.py http://192.168.1.105:8080/video
```
*(Press `q` in the OpenCV window to exit.)*

---

## 📁 Project Structure

```text
AI_Driving_Copilot/
├── assets/
│   ├── dashboard_main.png                  # Main HUD & lane departure alert screenshot
│   └── dashboard_trends.png                # Multi-vehicle tracking & live chart screenshot
├── app.py                                  # Streamlit entry-point wrapper
├── streamlit_app.py                        # Main Real-Time Streamlit Dashboard UI
├── copilot_engine.py                       # Core perception, ByteTrack, RAG & async LLM engine
├── copilot_v7_tracking.py                  # Standalone real-time OpenCV desktop runner
├── traffic_rules.txt                       # Knowledge base for FAISS RAG traffic rules
├── road.mp4                                # Sample driving footage
├── yolov8n.pt                              # Pre-trained YOLOv8 nano weights
├── requirements.txt                        # Python dependencies
└── run_dashboard.bat                       # Windows one-click dashboard launcher
```

---

<div align="center">
Built with ❤️ using Python, YOLOv8, OpenCV, FAISS, Ollama & Streamlit.
</div>
