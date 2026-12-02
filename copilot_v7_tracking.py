import cv2
import numpy as np
import time
import os
import json
import threading
import queue
from ultralytics import YOLO
import supervision as sv

# =====================
# LOAD MODELS & RAG
# =====================

model = YOLO("yolov8n.pt")
tracker = sv.ByteTrack()

# Graceful sign model loading
sign_model_path = r"C:\Users\skku8\Downloads\traffic_sign\runs\detect\train-3\weights\best.pt"
if os.path.exists(sign_model_path):
    print(f"Loading custom traffic sign model from {sign_model_path}")
    sign_model = YOLO(sign_model_path)
else:
    print("Custom sign weights not found at target path. Using YOLOv8n for sign/light detection.")
    sign_model = model

# RAG SETUP
rules = []
embed_model = None
index = None

try:
    from sentence_transformers import SentenceTransformer
    import faiss

    with open("traffic_rules.txt", "r", encoding="utf-8") as f:
        rules = [r.strip() for r in f.read().split("\n\n") if r.strip()]

    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    rule_embeddings = embed_model.encode(rules)
    index = faiss.IndexFlatL2(rule_embeddings.shape[1])
    index.add(np.array(rule_embeddings, dtype=np.float32))
    print("RAG Index loaded successfully.")
except Exception as e:
    print(f"RAG initialization note: {e}")

# =====================
# ASYNC LLM WORKER
# =====================
try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

llm_queue = queue.Queue(maxsize=1)
latest_ai_advice = "• Maintain safe distance\n• Stay focused on lane\n• Expect sudden stops"

def llm_worker_thread():
    global latest_ai_advice
    while True:
        data = llm_queue.get()
        try:
            if OLLAMA_AVAILABLE:
                prompt = f"""
You are an AI driving assistant.
Cars: {data['cars']}
People: {data['people']}
Traffic: {data['traffic']}
Risk: {data['risk']}
Lane Status: {data['lane_status']}
Traffic Sign: {data['sign']}
Action: {data['action']}
Traffic Rule: {data['rule']}

Provide driving advice based on the road situation.
Rules:
- Give exactly 3 bullet points.
- Maximum 5 words per bullet.
- Focus on safety.
- Do not explain.
"""
                response = ollama.chat(
                    model="phi3",
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": 0.2, "num_predict": 50}
                )
                advice = response["message"]["content"].strip()
                if advice:
                    latest_ai_advice = advice
                    print("\n[AI Copilot Advice Updated]:\n" + latest_ai_advice)
        except Exception as e:
            pass
        finally:
            llm_queue.task_done()

llm_thread = threading.Thread(target=llm_worker_thread, daemon=True)
llm_thread.start()

# =====================
# LOAD VIDEO / CAMERA
# =====================
import sys

video_source = "road.mp4"
is_live = False

if len(sys.argv) > 1:
    arg = sys.argv[1]
    if arg.isdigit():
        video_source = int(arg)
        is_live = True
    else:
        video_source = arg
        if arg.startswith("http") or arg.startswith("rtsp"):
            is_live = True

if isinstance(video_source, int):
    print(f"Connecting to live camera device index {video_source} (DirectShow)...")
    cap = cv2.VideoCapture(video_source, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(video_source)
else:
    print(f"Opening video source: {video_source}")
    cap = cv2.VideoCapture(video_source)

if not cap.isOpened():
    print(f"Error: Could not open video source {video_source}")
    sys.exit(1)

prev_time = 0
last_llm_time = 0
previous_positions = {}

print("\nStarting Real-Time AI Driving Copilot (Press 'q' in window to exit)...")

while True:
    success, frame = cap.read()

    # Loop video continuously for pre-recorded demonstration
    if not success:
        if not is_live:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            success, frame = cap.read()
            if not success:
                break
        else:
            print("Live camera stream disconnected.")
            break

    # Resize to HD for real-time 30+ FPS processing on CPU
    frame = cv2.resize(frame, (1280, 720))
    height, width = frame.shape[:2]

    # =====================
    # FPS
    # =====================
    current_time = time.time()
    fps = 1 / (current_time - prev_time + 0.0001)
    prev_time = current_time

    # =====================
    # LANE DETECTION
    # =====================
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    mask = np.zeros_like(edges)
    polygon = np.array([
        [
            (int(width * 0.1), height),
            (int(width * 0.9), height),
            (int(width * 0.58), int(height * 0.62)),
            (int(width * 0.42), int(height * 0.62))
        ]
    ], np.int32)

    cv2.fillPoly(mask, polygon, 255)
    cropped_edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        cropped_edges,
        1,
        np.pi / 180,
        threshold=30,
        minLineLength=40,
        maxLineGap=80
    )

    # =====================
    # YOLO DETECTION
    # =====================
    results = model(frame, imgsz=480, verbose=False)
    annotated_frame = results[0].plot()

    # Traffic sign / light detection
    detected_sign = "None"
    action = "Drive Normally"

    # Check for traffic light or stop sign in primary model
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        if cls_name == "traffic light":
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            # Check light color from HSV
            crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
            if crop.size > 0:
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                ch = crop.shape[0]
                top_part = hsv[0:int(ch * 0.4), :]
                bot_part = hsv[int(ch * 0.6):ch, :]
                r_mask = cv2.inRange(top_part, np.array([0, 70, 70]), np.array([10, 255, 255]))
                g_mask = cv2.inRange(bot_part, np.array([40, 70, 70]), np.array([90, 255, 255]))
                if cv2.countNonZero(r_mask) > cv2.countNonZero(g_mask):
                    detected_sign = "red_traffic_light"
                    action = "STOP"
                else:
                    detected_sign = "green_traffic_light"
                    action = "GO"
        elif cls_name == "stop sign":
            detected_sign = "stop_sign"
            action = "BRAKE"

    # =====================
    # BYTE TRACK & SPEED
    # =====================
    try:
        detections = sv.Detections.from_ultralytics(results[0])
        # Filter vehicles
        v_ids = [k for k, v in model.names.items() if v in ["car", "truck", "bus", "motorcycle"]]
        v_mask = np.isin(detections.class_id, v_ids)
        detections = detections[v_mask]
        tracked_detections = tracker.update_with_detections(detections)

        for box, tracker_id, cls in zip(tracked_detections.xyxy, tracked_detections.tracker_id, tracked_detections.class_id):
            if tracker_id is None:
                continue
            x1, y1, x2, y2 = map(int, box)
            center_y = (y1 + y2) // 2

            speed_status = "Stable"
            if tracker_id in previous_positions:
                old_y = previous_positions[tracker_id]
                if center_y > old_y + 6:
                    speed_status = "Approaching"
                elif center_y < old_y - 6:
                    speed_status = "Moving Away"

            previous_positions[tracker_id] = center_y

            cv2.putText(
                annotated_frame,
                f"ID:{tracker_id}",
                (x1, max(20, y1 - 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )
            cv2.putText(
                annotated_frame,
                speed_status,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255) if speed_status == "Approaching" else (0, 255, 0),
                2
            )
    except Exception:
        pass

    # =====================
    # DRAW LANE LINES
    # =====================
    left_lines = []
    right_lines = []
    lane_status = "CENTER"

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            slope = (y2 - y1) / (x2 - x1 + 0.001)
            if abs(slope) < 0.4:
                continue
            if slope < 0:
                left_lines.append(line)
            else:
                right_lines.append(line)

        if len(left_lines) > 0:
            for line in left_lines[:3]:
                x1, y1, x2, y2 = line[0]
                cv2.line(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 4)

        if len(right_lines) > 0:
            for line in right_lines[:3]:
                x1, y1, x2, y2 = line[0]
                cv2.line(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 4)

    # LANE STATUS
    if len(left_lines) == 0 and len(right_lines) > 0:
        lane_status = "RIGHT"
    elif len(right_lines) == 0 and len(left_lines) > 0:
        lane_status = "LEFT"
    elif len(left_lines) > 0 and len(right_lines) > 0:
        lane_status = "CENTER"

    warning = ""
    if lane_status == "LEFT":
        warning = "WARNING: DRIFTING LEFT"
    elif lane_status == "RIGHT":
        warning = "WARNING: DRIFTING RIGHT"

    # =====================
    # OBJECT COUNTING & DISTANCE
    # =====================
    car_count = 0
    person_count = 0
    emergency_warning = False

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        box_area = (x2 - x1) * (y2 - y1)

        if class_name == "car":
            car_count += 1
        elif class_name == "person":
            person_count += 1

        if class_name in ["car", "truck", "bus"]:
            frame_center = width // 2
            vehicle_center = (x1 + x2) // 2
            distance = max(2, int(45000 / (box_area + 1)))

            cv2.putText(
                annotated_frame,
                f"{distance}m",
                (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            if abs(vehicle_center - frame_center) < int(width * 0.15) and distance < 8:
                emergency_warning = True

    # =====================
    # RISK & TRAFFIC
    # =====================
    risk = "LOW"
    if car_count > 8:
        risk = "MEDIUM"
    if car_count > 15 or person_count > 3:
        risk = "HIGH"

    traffic = "LOW" if car_count < 5 else "MEDIUM" if car_count < 10 else "HIGH"

    # DRIVING SCORE
    score = 100
    if risk == "MEDIUM":
        score -= 20
    elif risk == "HIGH":
        score -= 40
    if traffic == "HIGH":
        score -= 20
    if emergency_warning:
        score -= 20
    score = max(score, 10)

    # RAG LOOKUP
    retrieved_rule = "Follow standard road safety laws."
    if detected_sign != "None" and index is not None and embed_model is not None:
        try:
            query_embedding = embed_model.encode([detected_sign])
            distances, indices = index.search(np.array(query_embedding, dtype=np.float32), k=1)
            retrieved_rule = rules[indices[0][0]]
        except Exception:
            pass

    # SAVE STATUS TO JSON
    status_data = {
        "cars": car_count,
        "people": person_count,
        "traffic": traffic,
        "risk": risk,
        "lane_status": lane_status,
        "sign": detected_sign,
        "action": action,
        "score": score,
        "ai_advice": latest_ai_advice
    }

    try:
        with open("ai_status.json", "w", encoding="utf-8") as f:
            json.dump(status_data, f)
    except Exception:
        pass

    # Trigger Async LLM every 10 seconds without freezing
    if time.time() - last_llm_time > 10:
        last_llm_time = time.time()
        if not llm_queue.full():
            llm_queue.put({
                "cars": car_count,
                "people": person_count,
                "traffic": traffic,
                "risk": risk,
                "lane_status": lane_status,
                "sign": detected_sign,
                "action": action,
                "rule": retrieved_rule
            })

    # =====================
    # DISPLAY HUD
    # =====================
    cv2.putText(annotated_frame, f"Cars: {car_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(annotated_frame, f"People: {person_count}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(annotated_frame, f"Risk: {risk}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if risk != "LOW" else (0, 255, 0), 2)
    cv2.putText(annotated_frame, f"Traffic: {traffic}", (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.putText(annotated_frame, f"Lane: {lane_status}", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    cv2.putText(annotated_frame, f"FPS: {int(fps)}", (20, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f"Score: {score}/100", (20, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(annotated_frame, f"Sign: {detected_sign}", (20, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    cv2.putText(annotated_frame, f"Action: {action}", (20, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    if warning:
        cv2.putText(annotated_frame, warning, (width // 2 - 200, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 140, 255), 3)

    if emergency_warning:
        cv2.rectangle(annotated_frame, (width // 2 - 250, 80), (width // 2 + 250, 140), (0, 0, 255), -1)
        cv2.putText(annotated_frame, "DANGER: BRAKE NOW!", (width // 2 - 220, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)

    # Advice panel on right side of frame
    cv2.putText(annotated_frame, "AI Advice:", (width - 450, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    adv_lines = latest_ai_advice.split("\n")
    y_off = 70
    for l in adv_lines[:3]:
        cv2.putText(annotated_frame, l[:45], (width - 450, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 2)
        y_off += 30

    cv2.imshow("AI Driving Copilot V7 - Real-Time", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
