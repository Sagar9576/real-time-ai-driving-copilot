import cv2
import numpy as np
import time
import json
import threading
import queue
import os
from pathlib import Path
from ultralytics import YOLO
import supervision as sv
import torch

# Maximize PyTorch CPU threading for ultra-fast inference
try:
    torch.set_num_threads(min(8, os.cpu_count() or 4))
except Exception:
    pass

# Optional RAG imports with graceful fallback
try:
    from sentence_transformers import SentenceTransformer
    import faiss
    RAG_AVAILABLE = True
except Exception:
    RAG_AVAILABLE = False

try:
    import ollama
    OLLAMA_AVAILABLE = True
except Exception:
    OLLAMA_AVAILABLE = False


class DrivingCopilotEngine:
    def __init__(self, weights_path="yolov8n.pt", rules_path="traffic_rules.txt", target_size=(640, 360)):
        self.target_size = target_size
        self.weights_path = weights_path
        self.rules_path = rules_path

        # 1. Load YOLO model
        print(f"[Copilot Engine] Loading YOLO model from {weights_path}...")
        self.model = YOLO(weights_path)

        # 2. Initialize ByteTrack tracker
        self.tracker = sv.ByteTrack()
        self.previous_positions = {}

        # 3. Setup RAG (Traffic Rules)
        self.rules = []
        self.embed_model = None
        self.faiss_index = None
        self._init_rag()

        # 4. Asynchronous LLM Advisor thread
        self.llm_queue = queue.Queue(maxsize=1)
        self.latest_ai_advice = "• Maintain safe distance\n• Stay focused on road\n• Drive with caution"
        self.last_llm_request_time = 0
        self.llm_model_name = "phi3"
        self._start_llm_worker()

        # Previous frame time for FPS
        self.prev_time = time.time()
        self.fps = 30.0

        # Frame skip and caching for extreme speed
        self.frame_idx = 0
        self.cached_tracked_detections = []
        self.cached_pedestrians = []
        self.cached_signs = []
        self.cached_lane_status = "CENTER"
        self.cached_lane_lines = None
        self.cached_telemetry = {}
        self.last_disk_write = 0

    def _init_rag(self):
        """Initializes SentenceTransformer and FAISS index for traffic rules."""
        if not RAG_AVAILABLE:
            return

        try:
            rules_file = Path(self.rules_path)
            if not rules_file.exists():
                default_rules = (
                    "STOP:\nDrivers must come to a complete stop before proceeding.\n\n"
                    "RED LIGHT:\nStop before the stop line and wait for green light.\n\n"
                    "GREEN LIGHT:\nProceed if the intersection is clear and safe.\n\n"
                    "YELLOW LIGHT:\nSlow down and prepare to stop safely if possible.\n\n"
                    "SPEED LIMIT:\nDrivers must not exceed the posted speed limit.\n\n"
                    "YIELD:\nGive way to other vehicles and pedestrians.\n\n"
                    "NO ENTRY:\nVehicles are strictly prohibited from entering."
                )
                rules_file.write_text(default_rules, encoding="utf-8")

            with open(rules_file, "r", encoding="utf-8") as f:
                content = f.read()
                self.rules = [r.strip() for r in content.split("\n\n") if r.strip()]

            self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")
            rule_embeddings = self.embed_model.encode(self.rules)
            self.faiss_index = faiss.IndexFlatL2(rule_embeddings.shape[1])
            self.faiss_index.add(np.array(rule_embeddings, dtype=np.float32))
            print("[Copilot Engine] FAISS RAG Index ready.")
        except Exception as e:
            print(f"[Copilot Engine] Warning: Failed to initialize RAG: {e}")
            self.embed_model = None
            self.faiss_index = None

    def retrieve_traffic_rule(self, query):
        """Retrieves most relevant traffic rule for detected signs/lights."""
        if not query or query == "None":
            return "Follow standard road safety regulations."

        if self.faiss_index is not None and self.embed_model is not None:
            try:
                q_emb = self.embed_model.encode([query])
                distances, indices = self.faiss_index.search(np.array(q_emb, dtype=np.float32), k=1)
                idx = indices[0][0]
                if 0 <= idx < len(self.rules):
                    return self.rules[idx]
            except Exception:
                pass

        q_lower = query.lower()
        for rule in self.rules:
            first_line = rule.split("\n")[0].lower()
            if any(k in first_line for k in q_lower.split()):
                return rule
        return "Observe standard traffic rules and maintain legal speed limit."

    def _start_llm_worker(self):
        """Runs the LLM query in a background daemon thread so video processing never freezes."""
        def worker():
            while True:
                prompt_data = self.llm_queue.get()
                try:
                    if OLLAMA_AVAILABLE:
                        prompt = f"""
You are an intelligent real-time AI Driving Copilot.
Situation:
- Cars: {prompt_data['cars']}, People: {prompt_data['people']}, Risk: {prompt_data['risk']}, Lane: {prompt_data['lane_status']}
- Sign: {prompt_data['sign']}, Action: {prompt_data['action']}

Provide exactly 3 short bullet points (max 5 words each). Actionable and safety focused:
"""
                        response = ollama.chat(
                            model=self.llm_model_name,
                            messages=[{"role": "user", "content": prompt}],
                            options={"temperature": 0.2, "num_predict": 40}
                        )
                        raw_advice = response["message"]["content"].strip()
                        # Strictly extract maximum 3 concise bullet points
                        clean_bullets = []
                        for line in raw_advice.split("\n"):
                            line_s = line.strip()
                            if not line_s or any(line_s.lower().startswith(skip) for skip in ["you are", "assistant", "situation", "cars:", "rules:", "example:", "action:"]):
                                continue
                            if line_s.startswith(("-", "*", "•")) or (len(line_s) > 2 and line_s[0].isdigit() and line_s[1] in [".", ")"]):
                                item = line_s.lstrip("-*• 0123456789.)").strip()
                                if item and len(item) > 2:
                                    clean_bullets.append(f"• {item[:35]}")
                            elif len(clean_bullets) < 2 and len(line_s) < 40:
                                clean_bullets.append(f"• {line_s[:35]}")
                            if len(clean_bullets) >= 3:
                                break

                        if clean_bullets:
                            self.latest_ai_advice = "\n".join(clean_bullets)
                        else:
                            self.latest_ai_advice = self._generate_heuristic_advice(prompt_data)
                    else:
                        self.latest_ai_advice = self._generate_heuristic_advice(prompt_data)
                except Exception:
                    self.latest_ai_advice = self._generate_heuristic_advice(prompt_data)
                finally:
                    self.llm_queue.task_done()

        t = threading.Thread(target=worker, daemon=True)
        t.start()

    def _generate_heuristic_advice(self, data):
        """Fast, robust rule-based advice generation when LLM is busy or offline."""
        bullets = []
        if data.get("emergency_warning"):
            bullets.append("• BRAKE IMMEDIATELY: Obstacle near")
        elif data.get("risk") == "HIGH":
            bullets.append("• High hazard ahead: Reduce speed")
        elif data.get("traffic") == "HIGH":
            bullets.append("• Dense traffic: Maintain buffer distance")
        else:
            bullets.append("• Speed optimal: Proceed safely")

        if data.get("lane_status") == "DRIFTING LEFT":
            bullets.append("• Steering: Steer slightly right")
        elif data.get("lane_status") == "DRIFTING RIGHT":
            bullets.append("• Steering: Steer slightly left")
        else:
            bullets.append("• Lane position: Well centered")

        sign = data.get("sign", "")
        if "RED" in sign or "STOP" in sign:
            bullets.append("• Full stop required ahead")
        elif "GREEN" in sign:
            bullets.append("• Clear path: Proceed through")
        elif data.get("people", 0) > 0:
            bullets.append("• Pedestrian detected: Watch curbs")
        else:
            bullets.append("• Stay alert: Scan mirrors")

        return "\n".join(bullets[:3])

    def detect_traffic_light_color(self, frame, x1, y1, x2, y2):
        """Inspects traffic light crop to determine Red, Yellow, or Green state."""
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 6 or y2 - y1 < 10:
            return "Traffic Light"

        crop = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        crop_h, crop_w = crop.shape[:2]

        top_hsv = hsv[0:int(crop_h * 0.4), :]
        mid_hsv = hsv[int(crop_h * 0.3):int(crop_h * 0.7), :]
        bot_hsv = hsv[int(crop_h * 0.6):crop_h, :]

        r_mask1 = cv2.inRange(top_hsv, np.array([0, 70, 70]), np.array([10, 255, 255]))
        r_mask2 = cv2.inRange(top_hsv, np.array([160, 70, 70]), np.array([180, 255, 255]))
        red_score = cv2.countNonZero(r_mask1) + cv2.countNonZero(r_mask2)

        y_mask = cv2.inRange(mid_hsv, np.array([15, 70, 70]), np.array([35, 255, 255]))
        yellow_score = cv2.countNonZero(y_mask)

        g_mask = cv2.inRange(bot_hsv, np.array([40, 70, 70]), np.array([90, 255, 255]))
        green_score = cv2.countNonZero(g_mask)

        threshold = max(6, int(crop_w * crop_h * 0.04))
        if red_score > threshold and red_score > yellow_score and red_score > green_score:
            return "RED TRAFFIC LIGHT"
        elif yellow_score > threshold and yellow_score > red_score and yellow_score > green_score:
            return "YELLOW TRAFFIC LIGHT"
        elif green_score > threshold and green_score > red_score and green_score > yellow_score:
            return "GREEN TRAFFIC LIGHT"
        return "TRAFFIC LIGHT"

    def process_lane_departure(self, frame, draw=True):
        """Fast lane line detection using ROI masking."""
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)

        mask = np.zeros_like(edges)
        polygon = np.array([[
            (int(width * 0.05), height),
            (int(width * 0.95), height),
            (int(width * 0.58), int(height * 0.60)),
            (int(width * 0.42), int(height * 0.60))
        ]], np.int32)
        cv2.fillPoly(mask, polygon, 255)
        cropped_edges = cv2.bitwise_and(edges, mask)

        lines = cv2.HoughLinesP(
            cropped_edges,
            rho=1,
            theta=np.pi / 180,
            threshold=25,
            minLineLength=30,
            maxLineGap=50
        )

        left_lines = []
        right_lines = []
        lane_status = "CENTER"

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                slope = (y2 - y1) / (x2 - x1 + 1e-5)
                if abs(slope) < 0.4 or abs(slope) > 4.0:
                    continue
                if slope < 0:
                    left_lines.append(line)
                else:
                    right_lines.append(line)

            left_x = []
            right_x = []

            if len(left_lines) > 0 and draw:
                for line in left_lines[:3]:
                    x1, y1, x2, y2 = line[0]
                    left_x.extend([x1, x2])
                    cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

            if len(right_lines) > 0 and draw:
                for line in right_lines[:3]:
                    x1, y1, x2, y2 = line[0]
                    right_x.extend([x1, x2])
                    cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

            camera_center = width // 2
            if left_x and right_x:
                lane_center_x = (int(np.mean(left_x)) + int(np.mean(right_x))) // 2
                deviation = camera_center - lane_center_x
                if deviation > 40:
                    lane_status = "DRIFTING RIGHT"
                elif deviation < -40:
                    lane_status = "DRIFTING LEFT"
                else:
                    lane_status = "CENTER"
            elif left_x and not right_x:
                lane_status = "DRIFTING LEFT"
            elif right_x and not left_x:
                lane_status = "DRIFTING RIGHT"
            else:
                lane_status = "CENTER"
        else:
            lane_status = "NO LANE DETECTED"

        return lane_status, lines

    def process_frame(self, frame, conf_threshold=0.40, enable_lane=True, enable_tracking=True, frame_skip=True):
        """Full real-time perception pipeline with adaptive frame skipping for 30-60 FPS."""
        t_start = time.time()
        self.frame_idx += 1

        # 1. Resize to target dimension
        h_orig, w_orig = frame.shape[:2]
        target_w, target_h = self.target_size
        if (w_orig, h_orig) != (target_w, target_h):
            frame = cv2.resize(frame, (target_w, target_h))

        h, w = frame.shape[:2]
        frame_center_x = w // 2

        # Determine whether to run heavy neural network on this frame
        run_full_inference = (not frame_skip) or (self.frame_idx % 2 == 0)

        # 2. Lane Detection
        if enable_lane:
            if run_full_inference or self.cached_lane_lines is None:
                lane_status, lines = self.process_lane_departure(frame, draw=True)
                self.cached_lane_status = lane_status
                self.cached_lane_lines = lines
            else:
                lane_status = self.cached_lane_status
                if self.cached_lane_lines is not None:
                    for line in self.cached_lane_lines[:3]:
                        x1, y1, x2, y2 = line[0]
                        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        else:
            lane_status = "DISABLED"

        # 3. Object Detection & Tracking
        car_count = 0
        person_count = 0
        truck_count = 0
        motorcycle_count = 0
        detected_sign = "None"
        emergency_warning = False
        closest_distance = 999

        if run_full_inference:
            # Run YOLO inference with optimized 384x384 tensor
            results = self.model(frame, conf=conf_threshold, imgsz=384, verbose=False)[0]

            vehicle_class_names = ["car", "truck", "bus", "motorcycle"]
            new_pedestrians = []
            new_signs = []

            for box in results.boxes:
                cls_id = int(box.cls[0])
                cls_name = self.model.names.get(cls_id, "")
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                if cls_name == "person":
                    person_count += 1
                    new_pedestrians.append((x1, y1, x2, y2, conf))
                elif cls_name in ["traffic light", "stop sign"]:
                    if cls_name == "traffic light":
                        light_state = self.detect_traffic_light_color(frame, x1, y1, x2, y2)
                        detected_sign = light_state
                    else:
                        detected_sign = "STOP SIGN"
                    new_signs.append((x1, y1, x2, y2, detected_sign))

            self.cached_pedestrians = new_pedestrians
            self.cached_signs = new_signs

            # Vehicle Tracking
            tracked_vehicles = []
            if enable_tracking and len(results) > 0:
                try:
                    sv_dets = sv.Detections.from_ultralytics(results)
                    v_cls_ids = [k for k, v in self.model.names.items() if v in vehicle_class_names]
                    mask = np.isin(sv_dets.class_id, v_cls_ids)
                    sv_dets = sv_dets[mask]
                    tracked_detections = self.tracker.update_with_detections(sv_dets)

                    for box, tracker_id, cls_id in zip(
                        tracked_detections.xyxy,
                        tracked_detections.tracker_id,
                        tracked_detections.class_id
                    ):
                        if tracker_id is None:
                            continue
                        x1, y1, x2, y2 = map(int, box)
                        center_y = (y1 + y2) // 2

                        motion_status = "Stable"
                        if tracker_id in self.previous_positions:
                            old_y = self.previous_positions[tracker_id]
                            diff = center_y - old_y
                            if diff > 4:
                                motion_status = "Approaching"
                            elif diff < -4:
                                motion_status = "Moving Away"
                        self.previous_positions[tracker_id] = center_y

                        v_label = self.model.names.get(int(cls_id), "Vehicle").capitalize()
                        tracked_vehicles.append((x1, y1, x2, y2, tracker_id, v_label, motion_status))

                except Exception:
                    pass

            self.cached_tracked_detections = tracked_vehicles
        else:
            # Reuse cached detections on skipped frames
            tracked_vehicles = self.cached_tracked_detections
            new_pedestrians = self.cached_pedestrians
            new_signs = self.cached_signs
            person_count = len(new_pedestrians)
            if new_signs:
                detected_sign = new_signs[0][4]

        # Draw Pedestrians
        for x1, y1, x2, y2, conf in self.cached_pedestrians:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 120, 0), 2)
            cv2.putText(frame, "Pedestrian", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 0), 1)

        # Draw Signs
        for x1, y1, x2, y2, s_label in self.cached_signs:
            color = (0, 0, 255) if "RED" in s_label or "STOP" in s_label else (0, 255, 0) if "GREEN" in s_label else (0, 255, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, s_label, (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Draw Vehicles & Calculate Proximity
        for x1, y1, x2, y2, tracker_id, v_label, motion_status in self.cached_tracked_detections:
            if v_label.lower() == "car":
                car_count += 1
            elif v_label.lower() in ["truck", "bus"]:
                truck_count += 1
            elif v_label.lower() == "motorcycle":
                motorcycle_count += 1

            box_w = x2 - x1
            box_h = y2 - y1
            box_area = box_w * box_h
            center_x = (x1 + x2) // 2

            distance_m = max(2, int(45000 / (box_area + 100)))
            if distance_m < closest_distance:
                closest_distance = distance_m

            # Emergency collision check
            if abs(center_x - frame_center_x) < int(w * 0.18) and distance_m < 8:
                emergency_warning = True

            box_color = (0, 0, 255) if motion_status == "Approaching" else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            cv2.putText(frame, f"ID:{tracker_id} {v_label}", (x1, max(15, y1 - 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            cv2.putText(frame, f"{motion_status} | {distance_m}m", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        total_vehicles = car_count + truck_count + motorcycle_count
        tracked_count = len(self.cached_tracked_detections)

        # Traffic Level
        traffic = "LOW" if total_vehicles < 5 else "MEDIUM" if total_vehicles < 12 else "HIGH"

        # Risk Level
        if emergency_warning:
            risk = "CRITICAL"
        elif total_vehicles > 14 or person_count > 3:
            risk = "HIGH"
        elif total_vehicles > 7 or person_count > 0:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        # Action Decision
        action = "MAINTAIN SPEED"
        sign_upper = detected_sign.upper()
        if emergency_warning:
            action = "EMERGENCY BRAKE"
        elif "RED" in sign_upper or "STOP" in sign_upper:
            action = "STOP FULLY"
        elif "YELLOW" in sign_upper:
            action = "SLOW DOWN"
        elif "GREEN" in sign_upper:
            action = "CLEAR TO PROCEED"
        elif lane_status == "DRIFTING LEFT":
            action = "STEER RIGHT"
        elif lane_status == "DRIFTING RIGHT":
            action = "STEER LEFT"
        elif risk == "HIGH":
            action = "REDUCE SPEED"

        # Driving Score
        score = 100
        if risk == "MEDIUM":
            score -= 15
        elif risk == "HIGH":
            score -= 35
        elif risk == "CRITICAL":
            score -= 50
        if traffic == "HIGH":
            score -= 10
        if lane_status in ["DRIFTING LEFT", "DRIFTING RIGHT"]:
            score -= 15
        if emergency_warning:
            score -= 20
        score = max(5, min(100, score))

        retrieved_rule = self.retrieve_traffic_rule(detected_sign)

        # Trigger Async LLM query every 10s
        curr_time = time.time()
        if curr_time - self.last_llm_request_time > 10:
            self.last_llm_request_time = curr_time
            payload = {
                "cars": car_count,
                "people": person_count,
                "traffic": traffic,
                "risk": risk,
                "lane_status": lane_status,
                "sign": detected_sign,
                "action": action,
                "traffic_rule": retrieved_rule,
                "emergency_warning": emergency_warning
            }
            if not self.llm_queue.full():
                self.llm_queue.put(payload)
            else:
                self.latest_ai_advice = self._generate_heuristic_advice(payload)

        # HUD Overlays
        if emergency_warning:
            cv2.rectangle(frame, (10, 10), (w - 10, 48), (0, 0, 220), -1)
            cv2.putText(frame, "CRITICAL: COLLISION HAZARD - BRAKE NOW!", (int(w * 0.05), 36),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2)
        elif lane_status in ["DRIFTING LEFT", "DRIFTING RIGHT"]:
            cv2.rectangle(frame, (10, 10), (w - 10, 40), (0, 140, 255), -1)
            cv2.putText(frame, f"LANE WARNING: {lane_status}", (int(w * 0.15), 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # Measure FPS
        t_end = time.time()
        elapsed = t_end - self.prev_time
        self.prev_time = t_end
        instant_fps = 1.0 / (elapsed + 1e-5)
        self.fps = 0.85 * self.fps + 0.15 * instant_fps
        inference_ms = (t_end - t_start) * 1000

        cv2.putText(frame, f"FPS: {int(self.fps)} ({inference_ms:.1f}ms)",
                    (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 200), 1)

        telemetry = {
            "fps": round(self.fps, 1),
            "inference_ms": round(inference_ms, 1),
            "cars": car_count,
            "people": person_count,
            "trucks": truck_count,
            "motorcycles": motorcycle_count,
            "total_vehicles": total_vehicles,
            "tracked_vehicles": tracked_count,
            "traffic": traffic,
            "risk": risk,
            "lane_status": lane_status,
            "sign": detected_sign,
            "action": action,
            "score": score,
            "emergency_warning": emergency_warning,
            "closest_distance": closest_distance if closest_distance < 999 else None,
            "ai_advice": self.latest_ai_advice,
            "retrieved_rule": retrieved_rule,
            "timestamp": time.strftime("%H:%M:%S")
        }

        # Throttled disk write (once per second, not every frame)
        if curr_time - self.last_disk_write > 1.0:
            self.last_disk_write = curr_time
            try:
                with open("ai_status.json", "w", encoding="utf-8") as f:
                    json.dump(telemetry, f)
            except Exception:
                pass

        return frame, telemetry
