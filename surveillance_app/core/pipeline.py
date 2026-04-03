# =========================================================
# INTEGRATED SURVEILLANCE PIPELINE v4
#
# STEP 1: Scan ALL persons → detect smoking → lock P-001
# STEP 2: Track P-001 via Re-ID → wait until P-001 is
#         VERY CLOSE to a car (tight proximity threshold)
# STEP 3: When P-001 close to car → lock that car as V-001
# STEP 4: Track V-001 ONLY → license plate detection on
#         V-001 ONLY with high confidence threshold
#
# KEY CHANGES vs v3:
#  - ONLY detect class=2 (car). No motorbikes/buses/trucks.
#  - Person-car proximity: person bbox edge must nearly touch
#    car bbox (distance < car_height * 0.5)
#  - Plate confidence threshold raised to 0.75
#  - Plate IoU deduplication to avoid saving duplicates
#  - step1/2/3/4_completed flags written reliably for UI
# =========================================================

import cv2
import torch
import numpy as np
import math
import os
import json
import base64
import queue
from pathlib import Path
from ultralytics import YOLO
from torchvision import transforms
from scipy.spatial.distance import cosine

try:
    import torchreid
    TORCHREID_AVAILABLE = True
except Exception:
    TORCHREID_AVAILABLE = False

try:
    from tensorflow.keras.models import load_model as _tf_load
    from tensorflow.keras.utils import img_to_array as _img_to_arr
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

# =========================================================
# CONFIG
# =========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PERSON_CLASS = 0
CAR_CLASS    = 2   # ONLY class 2 = car (no bikes / buses / trucks)

SMOKE_THRESHOLD          = 0.50   # smoking CNN confidence gate
REID_THRESHOLD           = 0.35   # person Re-ID cosine distance (lower = stricter)
CAR_REID_THRESHOLD       = 0.34   # fused car Re-ID threshold

# Proximity: person bbox CENTRE must be within
# (car_height * PROXIMITY_RATIO) pixels of the nearest
# edge of the car bbox.  0.5 = must be very close / touching.
PERSON_CAR_PROXIMITY_RATIO = 0.5

TARGET_FRAMES        = 12    # frames to build robust car embedding
IMAGE_SIZE           = (224, 224)
MIN_CAR_AREA         = 4000  # px² — ignore tiny far cars
PROCESS_EVERY_N      = 2
MAX_PLATE_SAVES      = 50
PLATE_CONF_THRESHOLD = 0.75  # HIGH — reduces false detections
PLATE_IOU_DEDUP      = 0.45  # suppress duplicate plate boxes
MIN_PLATE_AREA       = 400   # px² — reject tiny noise crops

# =========================================================
# STEP STATES
# =========================================================
STEP_1 = "STEP1_SCAN_SMOKING"
STEP_2 = "STEP2_TRACK_PERSON"
STEP_3 = "STEP3_LOCK_CAR"
STEP_4 = "STEP4_TRACK_CAR"

STEP_COLORS = {
    STEP_1: (0,   200, 255),
    STEP_2: (0,   255, 136),
    STEP_3: (255, 187,   0),
    STEP_4: (255, 100, 100),
}
STEP_LABELS = {
    STEP_1: "STEP 1 — SCANNING FOR SMOKER",
    STEP_2: "STEP 2 — TRACKING P-001",
    STEP_3: "STEP 3 — LOCKING TARGET CAR",
    STEP_4: "STEP 4 — TRACKING V-001 / PLATES",
}


# =========================================================
class SurveillancePipeline:

    def __init__(self, smoke_model_path=None, plate_model_path=None,
                 progress_callback=None, frame_queue: queue.Queue = None):
        self.cb          = progress_callback
        self.frame_queue = frame_queue
        self._log("Initializing pipeline…")

        # YOLO: only persons + cars
        self.detector = YOLO("yolov8n.pt")
        self._log("YOLOv8 detector loaded")

        # Plate detector
        self.plate_detector = None
        if not plate_model_path:
            for c in ["license_plate_detector.pt",
                      "../license_plate_detector.pt",
                      "models/license_plate_detector.pt"]:
                if os.path.exists(c):
                    plate_model_path = c
                    break
        if plate_model_path and os.path.exists(plate_model_path):
            self.plate_detector = YOLO(plate_model_path)
            self._log("License-plate detector loaded")
        else:
            self._log("[WARN] No plate model — plate detection skipped")

        # Smoking CNN
        self.smoke_model = None
        if not smoke_model_path:
            for c in ["best_model.h5", "../best_model.h5", "models/best_model.h5"]:
                if os.path.exists(c):
                    smoke_model_path = c
                    break
        if smoke_model_path and os.path.exists(smoke_model_path) and TF_AVAILABLE:
            try:
                self.smoke_model = _tf_load(smoke_model_path, compile=False)
                self._log("Smoking CNN loaded")
            except Exception as e:
                self._log(f"[WARN] Cannot load smoke model: {e}")
        else:
            self._log("[WARN] No smoke model")

        # Re-ID
        self.reid_model = None
        if TORCHREID_AVAILABLE:
            try:
                self.reid_model = torchreid.models.build_model(
                    name="osnet_x1_0", num_classes=1000, pretrained=True)
                self.reid_model.fc = torch.nn.Identity()
                self._log("OSNet Re-ID loaded")
            except Exception as e:
                self._log(f"[WARN] OSNet failed: {e}")
        if self.reid_model is None:
            from torchvision import models as tv_m
            self.reid_model = tv_m.resnet50(weights=None)
            self.reid_model.fc = torch.nn.Identity()
            self._log("ResNet50 Re-ID loaded (fallback)")
        self.reid_model.eval().to(DEVICE)

        self.reid_tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                  [0.229, 0.224, 0.225])
        ])
        self._log("Pipeline ready ✓")

    # ── utils ─────────────────────────────────────────────────────────────────
    def _log(self, msg):
        print(msg)
        if self.cb:
            self.cb(msg=msg)

    def _progress(self, pct, msg=""):
        if self.cb:
            self.cb(pct=pct, msg=msg)

    def _push_frame(self, frame, label=""):
        if self.frame_queue is None:
            return
        try:
            _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
            b64 = base64.b64encode(buf).decode('utf-8')
            self.frame_queue.put_nowait({"frame": b64, "label": label})
        except queue.Full:
            pass

    # ── detection — ONLY person (0) and car (2) ───────────────────────────────
    def _detect(self, frame):
        res = self.detector(
            frame, classes=[PERSON_CLASS, CAR_CLASS], verbose=False)[0]
        persons, cars = [], []
        for box in res.boxes:
            cls  = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            obj = {"bbox": (x1, y1, x2, y2), "crop": crop, "conf": conf}
            if cls == PERSON_CLASS:
                persons.append(obj)
            elif cls == CAR_CLASS and (x2-x1)*(y2-y1) >= MIN_CAR_AREA:
                cars.append(obj)
        return persons, cars

    def _smoke(self, crop):
        if not self.smoke_model or not TF_AVAILABLE:
            return "Unknown", 0.0
        try:
            img = cv2.resize(crop, IMAGE_SIZE)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = _img_to_arr(img) / 255.0
            img = np.expand_dims(img, 0)
            p = float(self.smoke_model.predict(img, verbose=0)[0][0])
            return ("Smoking" if p > SMOKE_THRESHOLD else "Not Smoking"), p
        except Exception:
            return "Unknown", 0.0

    def _embed(self, crop):
        try:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            t   = self.reid_tf(rgb).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                e = self.reid_model(t)
            e = e.cpu().numpy().flatten()
            n = np.linalg.norm(e)
            return e / n if n > 0 else e
        except Exception:
            return None

    def _hist(self, crop):
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h   = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(h, h)
        return h.flatten()

    def _fuse_car(self, emb, hist, ref_emb, ref_hist):
        rs = cosine(emb, ref_emb)
        cs = cv2.compareHist(
            hist.reshape(30, 32).astype(np.float32),
            ref_hist.reshape(30, 32).astype(np.float32),
            cv2.HISTCMP_BHATTACHARYYA)
        return (0.7 * rs + 0.3 * cs), rs, cs

    # ── STRICT proximity: person bbox centre → nearest car edge ──────────────
    @staticmethod
    def _person_close_to_car(person_bbox, car_bbox):
        """
        Returns (is_close, dist_px, threshold_px).
        Uses the distance from person bbox CENTRE to the nearest
        point on the car bounding-box rectangle.
        Threshold = car_height * PERSON_CAR_PROXIMITY_RATIO.
        """
        px1, py1, px2, py2 = person_bbox
        cx1, cy1, cx2, cy2 = car_bbox
        pcx = (px1 + px2) // 2
        pcy = (py1 + py2) // 2
        # Nearest point on car rect
        nx = max(cx1, min(pcx, cx2))
        ny = max(cy1, min(pcy, cy2))
        dist = math.hypot(pcx - nx, pcy - ny)
        thr  = (cy2 - cy1) * PERSON_CAR_PROXIMITY_RATIO
        return dist < thr, round(dist, 1), round(thr, 1)

    # ── IoU for plate deduplication ───────────────────────────────────────────
    @staticmethod
    def _iou(a, b):
        ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
        inter = max(0, ix2-ix1) * max(0, iy2-iy1)
        if inter == 0:
            return 0.0
        ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
        return inter / ua if ua > 0 else 0.0

    # ── Plate detection (V-001 only, high-confidence) ─────────────────────────
    def _detect_plates(self, frame, car, out_dir, plate_counter,
                       fi, seen_coords):
        found = []
        if not self.plate_detector:
            return found
        plates_dir = os.path.join(out_dir, "plates")
        os.makedirs(plates_dir, exist_ok=True)

        cx1, cy1, cx2, cy2 = car["bbox"]
        vcrop = frame[cy1:cy2, cx1:cx2]
        if vcrop.size == 0:
            return found

        plate_res = self.plate_detector(vcrop, verbose=False)[0]
        for pb in plate_res.boxes:
            conf = float(pb.conf[0]) if pb.conf is not None else 0.0
            if conf < PLATE_CONF_THRESHOLD:          # HIGH CONF GATE
                continue

            px1, py1, px2, py2 = map(int, pb.xyxy[0])
            pcrop = vcrop[py1:py2, px1:px2]
            if pcrop.size == 0:
                continue
            if (px2-px1)*(py2-py1) < MIN_PLATE_AREA:  # size gate
                continue

            abs_coords = (cx1+px1, cy1+py1, cx1+px2, cy1+py2)

            # Deduplicate by IoU
            if any(self._iou(abs_coords, sc) > PLATE_IOU_DEDUP
                   for sc in seen_coords):
                continue
            seen_coords.append(abs_coords)

            img_path = img_b64 = None
            if plate_counter[0] < MAX_PLATE_SAVES:
                fname    = f"plate_{plate_counter[0]:04d}.jpg"
                img_path = os.path.join(plates_dir, fname)
                h, w     = pcrop.shape[:2]
                scale    = max(1, int(120 / max(h, 1)))
                big      = cv2.resize(pcrop, (w*scale, h*scale),
                                      interpolation=cv2.INTER_CUBIC)
                cv2.imwrite(img_path, big)
                _, buf  = cv2.imencode('.jpg', big, [cv2.IMWRITE_JPEG_QUALITY, 92])
                img_b64 = base64.b64encode(buf).decode('utf-8')
                plate_counter[0] += 1

            found.append({
                "frame":      fi,
                "abs_coords": abs_coords,
                "car_bbox":   list(car["bbox"]),
                "conf":       round(conf, 3),
                "img_path":   img_path,
                "img_b64":    img_b64,
            })
        return found

    # ── drawing ───────────────────────────────────────────────────────────────
    @staticmethod
    def _center(box):
        x1, y1, x2, y2 = box
        return (x1+x2)//2, (y1+y2)//2

    def _hud(self, frame, step, info):
        color = STEP_COLORS[step]
        label = STEP_LABELS[step]
        rows  = list(info.items())
        hbox  = 22 + len(rows)*22 + 8
        ov    = frame.copy()
        cv2.rectangle(ov, (8, 8), (430, hbox), (10, 10, 20), -1)
        cv2.addWeighted(ov, 0.72, frame, 0.28, 0, frame)
        cv2.rectangle(frame, (8, 8), (430, 30),
                      tuple(int(c*0.35) for c in color), -1)
        cv2.putText(frame, label, (14, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)
        for i, (k, v) in enumerate(rows):
            cv2.putText(frame, f"  {k}: {v}", (14, 46+i*22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

    def _badge(self, frame, text, pos, bg, txt=(255, 255, 255)):
        x, y = pos
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        cv2.rectangle(frame, (x, y-th-10), (x+tw+8, y), bg, -1)
        cv2.putText(frame, text, (x+4, y-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, txt, 2)

    def _draw_plate_box(self, frame, coords):
        px1, py1, px2, py2 = coords
        cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 255, 255), 2)
        cv2.putText(frame, "LICENSE PLATE", (px1, py1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 2)

    # =========================================================
    # MAIN ENTRY
    # =========================================================
    def process_videos(self, video_paths, output_dir):
        os.makedirs(output_dir, exist_ok=True)

        results = {
            "smoking_detected":      False,
            "smoking_person_id":     None,
            "step1_completed":       False,
            "step1_video":           None,
            "step1_frame":           None,
            "person_tracked_frames": 0,
            "step2_completed":       False,
            "person_reached_car":    False,
            "person_reached_video":  None,
            "person_reached_frame":  None,
            "target_car_id":         None,
            "car_locked_video":      None,
            "car_locked_frame":      None,
            "step3_completed":       False,
            "license_plates":        [],
            "car_reid_matches":      0,
            "step4_completed":       False,
            "person_car_events":     [],
            "video_stats":           [],
            "output_videos":         [],
        }

        plate_counter     = [0]
        seen_plate_coords = []   # global dedup

        state = {
            "step":           STEP_1,
            "p_emb":          None,
            "car_emb":        None,
            "car_hist":       None,
            "car_embs_buf":   [],
            "car_hist_buf":   [],
            "last_p_bbox":    None,
            "_candidate_car": None,
        }

        total = len(video_paths)
        for vi, vpath in enumerate(video_paths, start=1):
            self._log(f"=== VIDEO {vi}/{total} step={state['step']} ===")
            self._progress(int((vi-1)/total*90)+5, f"Processing Video {vi}…")
            vstats = self._process_video(
                vpath, vi, output_dir, results, state,
                plate_counter, seen_plate_coords, total)
            results["video_stats"].append(vstats)

        if state["step"] == STEP_4:
            results["step4_completed"] = True

        self._progress(96, "Saving results…")
        results_for_file = dict(results)
        results_for_file["license_plates"] = [
            {k: v for k, v in pl.items() if k != "img_b64"}
            for pl in results["license_plates"]
        ]
        with open(os.path.join(output_dir, "results.json"), 'w') as f:
            json.dump(results_for_file, f, indent=2)

        if self.frame_queue is not None:
            self.frame_queue.put(None)
        self._progress(100, "Done!")
        return results

    # ── per-video ─────────────────────────────────────────────────────────────
    def _process_video(self, path, vid_num, out_dir, results, state,
                       plate_counter, seen_plate_coords, total_videos):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return {"video": f"Video {vid_num}", "error": "Cannot open"}

        fps    = cap.get(cv2.CAP_PROP_FPS) or 25
        W      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        out_p  = os.path.join(out_dir, f"video{vid_num}_analyzed.mp4")
        writer = cv2.VideoWriter(out_p, cv2.VideoWriter_fourcc(*'mp4v'),
                                 fps, (W, H))
        results["output_videos"].append(out_p)

        smoke_frames = 0
        prox_events  = []
        fi            = 0
        last_persons, last_cars = [], []

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            fi += 1

            do_detect = (fi % PROCESS_EVERY_N == 0)
            if do_detect:
                persons, cars = self._detect(frame)
                last_persons, last_cars = persons, cars
            else:
                persons, cars = last_persons, last_cars

            step = state["step"]

            if step == STEP_1:
                frame = self._step1(
                    frame, fi, vid_num, persons, state, results, do_detect)
                if results["smoking_detected"]:
                    smoke_frames += 1

            elif step == STEP_2:
                frame, prox = self._step2(
                    frame, fi, vid_num, persons, cars,
                    state, results, do_detect)
                prox_events.extend(prox)
                results["person_tracked_frames"] += 1

            elif step == STEP_3:
                frame = self._step3(
                    frame, fi, vid_num, cars, state, results, do_detect)

            elif step == STEP_4:
                frame = self._step4(
                    frame, fi, vid_num, cars, state, results,
                    out_dir, plate_counter, seen_plate_coords, do_detect)

            # HUD
            hud = {"Frame": f"{fi}/{total}", "Video": vid_num}
            if step == STEP_1:
                hud["Status"] = "Scanning for smoker…"
            elif step == STEP_2:
                hud["P-001"] = "LOCKED — tracking"
                hud["Waiting"] = "person close to car"
            elif step == STEP_3:
                hud["P-001"] = "NEAR CAR"
                hud["Embed"] = f"{len(state['car_embs_buf'])}/{TARGET_FRAMES}"
            elif step == STEP_4:
                hud["V-001"] = "LOCKED"
                hud["Plates"] = len(results["license_plates"])
            self._hud(frame, state["step"], hud)

            writer.write(frame)
            if fi % 3 == 0:
                self._push_frame(
                    frame,
                    f"Video {vid_num} | {STEP_LABELS[state['step']]}")

            base_pct = int((vid_num-1)/total_videos*90)+5
            span     = int(90/total_videos)
            self._progress(
                base_pct + int(fi/total*span),
                f"Video {vid_num} | {STEP_LABELS[state['step']]} | "
                f"frame {fi}/{total}")

        cap.release()
        writer.release()
        results["person_car_events"].extend(prox_events)
        return {
            "video":             f"Video {vid_num}",
            "frames":            fi,
            "smoking_frames":    smoke_frames,
            "car_reid_matches":  results["car_reid_matches"],
            "plates_found":      sum(1 for p in results["license_plates"]
                                     if p.get("video") == vid_num),
            "person_car_events": len(prox_events),
            "output":            out_p,
        }

    # =========================================================
    # STEP 1
    # =========================================================
    def _step1(self, frame, fi, vid_num, persons, state, results, do_detect):
        for p in persons:
            x1, y1, x2, y2 = p["bbox"]
            lbl, prob = self._smoke(p["crop"])

            if lbl == "Smoking" and state["p_emb"] is None:
                emb = self._embed(p["crop"])
                if emb is not None:
                    state["p_emb"]       = emb
                    state["last_p_bbox"] = p["bbox"]
                    results.update({
                        "smoking_detected":  True,
                        "smoking_person_id": "P-001",
                        "step1_completed":   True,
                        "step1_video":       vid_num,
                        "step1_frame":       fi,
                    })
                    state["step"] = STEP_2
                    self._log(
                        f"  [STEP 1→2] P-001 locked @ V{vid_num} f{fi}")
                    cv2.rectangle(frame, (x1,y1),(x2,y2),(0,0,255),3)
                    self._badge(frame,
                                f"P-001 LOCKED  conf={prob:.2f}",
                                (x1,y1),(180,0,0))
                else:
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,80,255),2)
                    self._badge(frame,f"SMOKING {prob:.2f}",(x1,y1),(0,0,180))
            elif lbl == "Smoking":
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,80,255),2)
                cv2.putText(frame,f"Smoking {prob:.2f}",(x1,y1-6),
                            cv2.FONT_HERSHEY_SIMPLEX,0.44,(0,80,255),1)
            else:
                cv2.rectangle(frame,(x1,y1),(x2,y2),(65,65,65),1)
                cv2.putText(frame,"Person",(x1,y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX,0.38,(65,65,65),1)
        return frame

    # =========================================================
    # STEP 2 — strict proximity to CARS ONLY
    # =========================================================
    def _step2(self, frame, fi, vid_num, persons, cars, state, results, do_detect):
        prox_events = []
        target_bbox = None

        # Locate P-001
        for p in persons:
            x1, y1, x2, y2 = p["bbox"]
            is_target = False
            if do_detect and state["p_emb"] is not None:
                emb = self._embed(p["crop"])
                if emb is not None and cosine(emb, state["p_emb"]) < REID_THRESHOLD:
                    is_target = True
                    state["last_p_bbox"] = p["bbox"]
                    # rolling update
                    ne = 0.9*state["p_emb"] + 0.1*emb
                    state["p_emb"] = ne / np.linalg.norm(ne)

            if is_target:
                target_bbox = p["bbox"]
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,100),3)
                self._badge(frame,"P-001 TRACKING",(x1,y1),(0,140,60))
            else:
                cv2.rectangle(frame,(x1,y1),(x2,y2),(60,60,60),1)
                cv2.putText(frame,"Person",(x1,y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX,0.38,(60,60,60),1)

        if target_bbox is None:
            target_bbox = state["last_p_bbox"]

        # Check ALL cars — but with STRICT proximity
        for car in cars:
            cx1, cy1, cx2, cy2 = car["bbox"]
            car_h = cy2 - cy1

            # Draw car dimly
            cv2.rectangle(frame,(cx1,cy1),(cx2,cy2),(100,60,0),1)
            cv2.putText(frame,"Car",(cx1,cy1-5),
                        cv2.FONT_HERSHEY_SIMPLEX,0.36,(100,60,0),1)

            if target_bbox is None:
                continue

            is_close, dist_px, thr_px = self._person_close_to_car(
                target_bbox, car["bbox"])

            # Show proximity line only when within 2x car height
            if dist_px < car_h * 2.0:
                pc = self._center(target_bbox)
                cc = self._center(car["bbox"])
                col = (0, 220, 60) if is_close else (160, 160, 0)
                cv2.line(frame, cc, pc, col, 1)
                mid = ((pc[0]+cc[0])//2, (pc[1]+cc[1])//2)
                cv2.putText(frame, f"dist={dist_px:.0f} thr={thr_px:.0f}",
                            mid, cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)

            if is_close:
                cv2.rectangle(frame,(cx1,cy1),(cx2,cy2),(0,200,200),2)
                self._badge(frame,"P-001 CLOSE TO CAR!",(cx1,cy1),(0,120,120))
                prox_events.append({
                    "frame":       fi,
                    "distance":    dist_px,
                    "car_bbox":    list(car["bbox"]),
                    "person_bbox": list(target_bbox),
                })
                results.update({
                    "person_reached_car":   True,
                    "person_reached_video": vid_num,
                    "person_reached_frame": fi,
                    "step2_completed":      True,
                })
                state["_candidate_car"] = car
                state["step"]           = STEP_3
                self._log(
                    f"  [STEP 2→3] P-001 CLOSE to car @ V{vid_num} f{fi} "
                    f"dist={dist_px}px thr={thr_px}px")
                break  # lock first car

        return frame, prox_events

    # =========================================================
    # STEP 3 — build car embedding
    # =========================================================
    def _step3(self, frame, fi, vid_num, cars, state, results, do_detect):
        candidate = state.get("_candidate_car")
        if candidate is None and cars:
            candidate = cars[0]

        for car in cars:
            cx1, cy1, cx2, cy2 = car["bbox"]
            oc = self._center(candidate["bbox"]) if candidate else (0,0)
            cc = self._center(car["bbox"])
            if math.hypot(oc[0]-cc[0], oc[1]-cc[1]) > 150:
                cv2.rectangle(frame,(cx1,cy1),(cx2,cy2),(35,35,35),1)
                continue

            buf = len(state["car_embs_buf"])
            cv2.rectangle(frame,(cx1,cy1),(cx2,cy2),(255,187,0),3)
            self._badge(frame,
                        f"BUILDING V-001 [{buf}/{TARGET_FRAMES}]",
                        (cx1,cy1),(150,100,0))

            if do_detect:
                e = self._embed(car["crop"])
                h = self._hist(car["crop"])
                if e is not None:
                    state["car_embs_buf"].append(e)
                    state["car_hist_buf"].append(h)
                    state["_candidate_car"] = car

            if len(state["car_embs_buf"]) >= TARGET_FRAMES:
                ce = np.mean(state["car_embs_buf"],axis=0)
                ce /= np.linalg.norm(ce)
                ch = np.mean(state["car_hist_buf"],axis=0)
                state["car_emb"]  = ce
                state["car_hist"] = ch
                results.update({
                    "target_car_id":    "V-001",
                    "car_locked_video": vid_num,
                    "car_locked_frame": fi,
                    "step3_completed":  True,
                })
                state["step"] = STEP_4
                self._log(f"  [STEP 3→4] V-001 locked @ V{vid_num} f{fi}")
                cv2.rectangle(frame,(cx1,cy1),(cx2,cy2),(255,0,255),3)
                self._badge(frame,"V-001 LOCKED!",(cx1,cy1),(140,0,140))
            break
        return frame

    # =========================================================
    # STEP 4 — track V-001 ONLY, plates on V-001 ONLY
    # =========================================================
    def _step4(self, frame, fi, vid_num, cars, state, results,
               out_dir, plate_counter, seen_plate_coords, do_detect):
        for car in cars:
            cx1, cy1, cx2, cy2 = car["bbox"]
            is_target   = False
            fused_score = 1.0

            if do_detect and state["car_emb"] is not None:
                e = self._embed(car["crop"])
                h = self._hist(car["crop"])
                if e is not None:
                    fused_score, _, _ = self._fuse_car(
                        e, h, state["car_emb"], state["car_hist"])
                    if fused_score < CAR_REID_THRESHOLD:
                        is_target = True

            if is_target:
                results["car_reid_matches"] += 1
                cv2.rectangle(frame,(cx1,cy1),(cx2,cy2),(0,255,80),3)
                self._badge(frame,
                            f"V-001  score={fused_score:.2f}",
                            (cx1,cy1),(0,140,40))

                if do_detect:
                    plates = self._detect_plates(
                        frame, car, out_dir, plate_counter,
                        fi, seen_plate_coords)
                    for pl in plates:
                        self._draw_plate_box(frame, pl["abs_coords"])
                        results["license_plates"].append({
                            "frame":         fi,
                            "video":         vid_num,
                            "conf":          pl["conf"],
                            "img_path":      pl["img_path"],
                            "img_b64":       pl["img_b64"],
                            "car_bbox":      pl["car_bbox"],
                            "is_target_car": True,
                        })

                # Slow rolling update
                if do_detect:
                    e = self._embed(car["crop"])
                    if e is not None:
                        ce = 0.95*state["car_emb"] + 0.05*e
                        state["car_emb"] = ce / np.linalg.norm(ce)
            else:
                # Other cars — completely ignored for plates
                cv2.rectangle(frame,(cx1,cy1),(cx2,cy2),(32,32,32),1)
                cv2.putText(frame,"other car",(cx1,cy1-4),
                            cv2.FONT_HERSHEY_SIMPLEX,0.34,(32,32,32),1)
        return frame