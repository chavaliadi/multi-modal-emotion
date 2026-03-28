from fastapi import APIRouter, UploadFile, File, WebSocket, WebSocketDisconnect
import cv2
import numpy as np
import time
import base64
import asyncio

from backend.services.face_emotion import EmotionDetector
from backend.services.smoothing import EmotionStateTracker
from backend.utils.logger import EmotionLogger
from backend.utils.config import (
    API_VERSION,
    CONF_THRESHOLD,
    FACE_SELECTION_STRATEGY,
    STALE_FRAME_THRESHOLD,
)

router = APIRouter(tags=["Emotion Analysis"])

detector = EmotionDetector()


@router.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return {
            "version": API_VERSION,
            "state": "no_face",
            "emotion": "no_face",
            "confidence": 0.0,
            "error": "Invalid image file",
        }

    results = detector.detect_emotion(img, backend='mtcnn')
    h, w = img.shape[:2]

    if not results:
        return {
            "version": API_VERSION,
            "state": "no_face",
            "emotion": "no_face",
            "confidence": 0.0,
            "timestamp": time.time(),
            "img_w": w,
            "img_h": h,
            "face_count": 0,
            "selection_strategy": FACE_SELECTION_STRATEGY,
            "faces": [],
        }

    dominant = detector.select_dominant_face(
        results, strategy=FACE_SELECTION_STRATEGY)
    dominant_summary = detector.format_face_summary(dominant)
    face_count = len(results)

    dominant_emotion = dominant_summary["emotion"]
    dominant_conf = dominant_summary["confidence"]
    state = "confident" if dominant_conf >= CONF_THRESHOLD else "uncertain"
    public_emotion = dominant_emotion if state == "confident" else "uncertain"

    faces = []
    for face in results:
        summary = detector.format_face_summary(face)
        summary["state"] = "confident" if summary["confidence"] >= CONF_THRESHOLD else "uncertain"
        faces.append(summary)

    return {
        "version": API_VERSION,
        "emotion": public_emotion,
        "confidence": dominant_conf,
        "state": state,
        "timestamp": time.time(),
        "region": dominant_summary["region"],
        "img_w": w,
        "img_h": h,
        "face_count": face_count,
        "selection_strategy": FACE_SELECTION_STRATEGY,
        "dominant_face": dominant_summary,
        "faces": faces,
    }


@router.websocket("/stream")
async def detect_video_stream(websocket: WebSocket):
    await websocket.accept()
    tracker = EmotionStateTracker()
    session_logger = EmotionLogger()
    no_face_streak = 0

    try:
        while True:
            data_text = await websocket.receive_text()

            if "," in data_text:
                encoded_data = data_text.split(",", 1)[1]
            else:
                encoded_data = data_text

            try:
                decoded_bytes = base64.b64decode(encoded_data)
                nparr = np.frombuffer(decoded_bytes, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            except Exception as e:
                print("Decode error:", e)
                continue

            if img is not None:
                # OOM Preemption: Clamp massive network camera dimensions to 640px bounding boxes
                h, w = img.shape[:2]
                if w > 640 or h > 640:
                    scale = min(640/w, 640/h)
                    img = cv2.resize(img, (int(w*scale), int(h*scale)))

                # Execute inference directly within isolated async thread to avoid Uvicorn Event-Loop starvation timeouts
                # Use faster opencv backend for live stream to maintain high FPS and perceived accuracy
                results = await asyncio.to_thread(detector.detect_emotion, img, backend='opencv')

                if results:
                    no_face_streak = 0
                    dominant = detector.select_dominant_face(
                        results, strategy=FACE_SELECTION_STRATEGY)
                    dominant_summary = detector.format_face_summary(dominant)
                    dom = dominant_summary["emotion"]
                    conf = dominant_summary["confidence"]

                    if conf < CONF_THRESHOLD:
                        state = "uncertain"
                        emotion = "uncertain"
                        insight = "Low confidence detection"
                    else:
                        state = "confident"
                        emotion, insight = tracker.process_prediction(
                            dom, conf)

                    session_logger.log_event(
                        final_emotion=emotion,
                        final_confidence=conf,
                        source="face",
                        state=state,
                        face_emotion=dom,
                        face_conf=conf,
                        face_count=len(results),
                        metadata={
                            "selection_strategy": FACE_SELECTION_STRATEGY},
                    )

                    await websocket.send_json({
                        "version": API_VERSION,
                        "emotion": emotion,
                        "insight": insight,
                        "confidence": conf,
                        "state": state,
                        "timestamp": time.time(),
                        "face_count": len(results),
                        "selection_strategy": FACE_SELECTION_STRATEGY,
                        "dominant_face": dominant_summary,
                    })
                else:
                    no_face_streak += 1
                    smoothed, insight = tracker._evaluate_state()
                    if no_face_streak >= STALE_FRAME_THRESHOLD:
                        state = "stale"
                        emotion = smoothed
                        insight = "Face temporarily absent; holding last stable state"
                    else:
                        state = "no_face"
                        emotion = "no_face"
                        insight = "No face detected"

                    session_logger.log_event(
                        final_emotion=emotion,
                        final_confidence=0.0,
                        source="face",
                        state=state,
                        face_emotion="no_face",
                        face_conf=0.0,
                        face_count=0,
                    )

                    await websocket.send_json({
                        "version": API_VERSION,
                        "emotion": emotion,
                        "insight": insight,
                        "confidence": 0.0,
                        "state": state,
                        "timestamp": time.time(),
                        "warning": "No face detected",
                        "face_count": 0,
                        "selection_strategy": FACE_SELECTION_STRATEGY,
                    })
    except WebSocketDisconnect:
        session_logger.flush_on_disconnect()
        print("Client disconnected from stream")
