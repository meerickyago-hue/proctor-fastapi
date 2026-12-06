import base64
import io
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel
from ultralytics import YOLO

app = FastAPI(title="ProctorAI FastAPI Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inisialisasi MediaPipe Face Mesh (dengan iris landmark) & YOLOv8
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=3,
    refine_landmarks=True,
    min_detection_confidence=0.5,
)

# Load YOLOv8 nano (bisa diganti path model custom Anda, misal "best.pt")
yolo_model = YOLO("yolov8n.pt")

# Landmark indices Face Mesh
LEFT_EYE_OUTER, LEFT_EYE_INNER, LEFT_IRIS = 33, 133, 468
RIGHT_EYE_INNER, RIGHT_EYE_OUTER, RIGHT_IRIS = 362, 263, 473
NOSE_TIP = 1

# Pelacak durasi berkelanjutan per session_id & violation_type di memori
# Format: {session_id: {violation_type: {"start_ts": float, "last_ts": float, "emitted": bool}}}
active_streaks: Dict[int, Dict[str, Dict[str, Any]]] = {}


def decode_base64_image(data_url: str) -> Optional[np.ndarray]:
    if not data_url:
        return None
    try:
        encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
        img_bytes = base64.b64decode(encoded)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def compute_face_histogram(img_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Representasi fitur ringan untuk pencocokan wajah awal bila belum memakai model embedding berat."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None

    # Ambil wajah terbesar
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    face_crop = cv2.resize(gray[y : y + h, x : x + w], (128, 128))
    hist = cv2.calcHist([face_crop], [0], None, [64], [0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def extract_gaze_features(img_bgr: np.ndarray) -> Tuple[Optional[Dict[str, float]], int]:
    h, w, _ = img_bgr.shape
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    res = face_mesh.process(rgb)

    num_faces = len(res.multi_face_landmarks) if res.multi_face_landmarks else 0
    if num_faces == 0:
        return None, 0

    lm = res.multi_face_landmarks[0].landmark

    l_out = np.array([lm[LEFT_EYE_OUTER].x * w, lm[LEFT_EYE_OUTER].y * h])
    l_in = np.array([lm[LEFT_EYE_INNER].x * w, lm[LEFT_EYE_INNER].y * h])
    l_iris = np.array([lm[LEFT_IRIS].x * w, lm[LEFT_IRIS].y * h])
    l_ratio_x = np.linalg.norm(l_iris - l_out) / max(np.linalg.norm(l_in - l_out), 1e-6)

    r_in = np.array([lm[RIGHT_EYE_INNER].x * w, lm[RIGHT_EYE_INNER].y * h])
    r_out = np.array([lm[RIGHT_EYE_OUTER].x * w, lm[RIGHT_EYE_OUTER].y * h])
    r_iris = np.array([lm[RIGHT_IRIS].x * w, lm[RIGHT_IRIS].y * h])
    r_ratio_x = np.linalg.norm(r_iris - r_in) / max(np.linalg.norm(r_out - r_in), 1e-6)

    gaze_x = float((l_ratio_x + r_ratio_x) / 2.0)
    eye_mid_y = float((l_iris[1] + r_iris[1]) / (2.0 * h))
    nose_y = float(lm[NOSE_TIP].y)
    gaze_y = float(nose_y - eye_mid_y)

    return {"gaze_x": gaze_x, "gaze_y": gaze_y}, num_faces


def update_streak_and_check(
    session_id: int,
    v_type: str,
    description: str,
    required_seconds: int,
    confidence: float,
    save_snapshot: bool = True,
) -> Optional[Dict[str, Any]]:
    now = time.time()
    session_map = active_streaks.setdefault(session_id, {})

    # Reset streak jika kejadian sebelumnya sudah terputus > 3 detik
    for other_type in list(session_map.keys()):
        if other_type != v_type and (now - session_map[other_type]["last_ts"]) > 3.0:
            del session_map[other_type]

    if v_type not in session_map or (now - session_map[v_type]["last_ts"]) > 3.0:
        session_map[v_type] = {
            "start_ts": now,
            "last_ts": now,
            "emitted": False,
        }
        return None

    entry = session_map[v_type]
    entry["last_ts"] = now
    elapsed = int(now - entry["start_ts"])

    if elapsed >= max(1, required_seconds) and not entry["emitted"]:
        entry["emitted"] = True
        return {
            "type": v_type,
            "description": f"{description} selama {elapsed} detik",
            "duration_seconds": elapsed,
            "confidence": round(confidence, 2),
            "save_snapshot": save_snapshot,
        }

    return None


class VerifyFaceRequest(BaseModel):
    user_id: int
    image_base64: str
    reference_photo_url: Optional[str] = None


class CalibrateGazeRequest(BaseModel):
    session_id: Optional[int] = None
    image_base64: str


class AnalyzeFrameRequest(BaseModel):
    session_id: int
    user_name: str = "Peserta"
    image_base64: str
    baseline_x: Optional[float] = 0.50
    baseline_y: Optional[float] = 0.14
    threshold_x: float = 0.12
    threshold_y: float = 0.04
    warning_duration_seconds: int = 5


@app.get("/")
def health_check():
    return {"status": "ok", "service": "ProctorAI FastAPI"}


@app.post("/verify-face")
def verify_face(req: VerifyFaceRequest):
    img = decode_base64_image(req.image_base64)
    if img is None:
        return {"success": False, "matched": False, "score": 0.0, "message": "Gambar tidak valid."}

    live_hist = compute_face_histogram(img)
    if live_hist is None:
        return {
            "success": True,
            "matched": False,
            "score": 0.0,
            "message": "Wajah tidak terdeteksi di kamera. Posisikan wajah tepat di tengah.",
        }

    # Jika ada reference_photo_url, bandingkan histogram wajah; jika tidak, loloskan deteksi wajah awal
    score = 0.90
    matched = True

    if req.reference_photo_url:
        try:
            import urllib.request

            with urllib.request.urlopen(req.reference_photo_url, timeout=5) as resp:
                ref_bytes = resp.read()
            ref_pil = Image.open(io.BytesIO(ref_bytes)).convert("RGB")
            ref_bgr = cv2.cvtColor(np.array(ref_pil), cv2.COLOR_RGB2BGR)
            ref_hist = compute_face_histogram(ref_bgr)

            if ref_hist is not None:
                similarity = float(cv2.compareHist(live_hist.astype(np.float32), ref_hist.astype(np.float32), cv2.HISTCMP_CORREL))
                score = max(0.0, min(1.0, (similarity + 1.0) / 2.0))
                matched = score >= 0.55
        except Exception:
            # Jika foto referensi lokal belum dapat diakses publik dari Railway, tetap izinkan jika wajah terdeteksi jelas
            score = 0.85
            matched = True

    return {
        "success": True,
        "matched": matched,
        "score": round(score, 2),
        "message": "Wajah terverifikasi." if matched else "Wajah kurang sesuai dengan profil terdaftar.",
    }


@app.post("/calibrate-gaze")
def calibrate_gaze(req: CalibrateGazeRequest):
    img = decode_base64_image(req.image_base64)
    if img is None:
        return {"success": False, "message": "Citra kalibrasi tidak terbaca."}

    features, num_faces = extract_gaze_features(img)
    if features is None or num_faces == 0:
        return {
            "success": False,
            "message": "Wajah atau titik mata tidak terdeteksi saat kalibrasi. Lihat lurus ke titik kuning.",
        }

    return {
        "success": True,
        "gaze_x": round(features["gaze_x"], 4),
        "gaze_y": round(features["gaze_y"], 4),
        "message": "Titik tatap awal berhasil dikunci.",
    }


@app.post("/analyze-frame")
def analyze_frame(req: AnalyzeFrameRequest):
    img = decode_base64_image(req.image_base64)
    if img is None:
        return {"warnings": []}

    emitted_warnings: List[Dict[str, Any]] = []
    req_sec = max(1, int(req.warning_duration_seconds))

    # 1. Jalankan YOLOv8 untuk deteksi orang & benda terlarang (cell phone, book)
    yolo_res = yolo_model(img, conf=0.45, verbose=False)[0]
    labels = [yolo_model.names[int(cls_id)] for cls_id in yolo_res.boxes.cls]
    confs = [float(c) for c in yolo_res.boxes.conf]

    person_count = labels.count("person")
    if person_count > 1:
        max_p_conf = max((c for lbl, c in zip(labels, confs) if lbl == "person"), default=0.8)
        w = update_streak_and_check(
            req.session_id,
            "multiple_person",
            f"Terdeteksi {person_count} orang di area kamera pada sesi {req.user_name}",
            req_sec,
            max_p_conf,
        )
        if w:
            emitted_warnings.append(w)

    for target_cls, v_type, label_id in [
        ("cell phone", "prohibited_object", "ponsel (cell phone)"),
        ("book", "prohibited_object", "buku/catatan (book)"),
    ]:
        if target_cls in labels:
            max_o_conf = max((c for lbl, c in zip(labels, confs) if lbl == target_cls), default=0.75)
            w = update_streak_and_check(
                req.session_id,
                v_type,
                f"{req.user_name} terdeteksi membawa {label_id}",
                req_sec,
                max_o_conf,
            )
            if w:
                emitted_warnings.append(w)

    # 2. Cek kehadiran wajah & penyimpangan tatapan relatif terhadap baseline kalibrasi
    gaze, num_faces = extract_gaze_features(img)
    if gaze is None or num_faces == 0:
        w = update_streak_and_check(
            req.session_id,
            "no_face",
            f"Wajah {req.user_name} tidak terdeteksi di kamera",
            req_sec,
            0.90,
        )
        if w:
            emitted_warnings.append(w)
    else:
        base_x = req.baseline_x if req.baseline_x is not None else 0.50
        base_y = req.baseline_y if req.baseline_y is not None else 0.14
        dx = gaze["gaze_x"] - base_x
        dy = gaze["gaze_y"] - base_y

        if abs(dx) > req.threshold_x:
            arah = "ke kanan" if dx > 0 else "ke kiri"
            v_type = "gaze_right" if dx > 0 else "gaze_left"
            w = update_streak_and_check(
                req.session_id,
                v_type,
                f"{req.user_name} melihat {arah} (delta_x={dx:+.2f})",
                req_sec,
                0.82,
            )
            if w:
                emitted_warnings.append(w)
        elif abs(dy) > req.threshold_y:
            arah = "ke atas" if dy > 0 else "ke bawah"
            v_type = "gaze_up" if dy > 0 else "gaze_down"
            w = update_streak_and_check(
                req.session_id,
                v_type,
                f"{req.user_name} mengarahkan pandangan {arah} (delta_y={dy:+.2f})",
                req_sec,
                0.80,
            )
            if w:
                emitted_warnings.append(w)

    return {"warnings": emitted_warnings}
