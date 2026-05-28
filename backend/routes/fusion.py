import os
# pyrefly: ignore [missing-import]
import cv2
import tempfile
import numpy as np
import asyncio
from fastapi import APIRouter, UploadFile, File

from backend.services.face_emotion import EmotionDetector
from backend.services.voice_emotion import VoiceEmotionAnalyzer
from backend.services.fusion import MultimodalFusionEngine
from backend.utils.config import API_VERSION, CONF_THRESHOLD, FACE_SELECTION_STRATEGY

router = APIRouter(tags=["Multimodal Fusion"])

# Initialize core intelligence services
face_detector = EmotionDetector()
voice_analyzer = VoiceEmotionAnalyzer()
fusion_engine = MultimodalFusionEngine()


@router.post("/detect/fusion")
async def detect_fusion(
    image: UploadFile = File(None),
    audio: UploadFile = File(None)
):
    """
    Standard Static Fusion: Processes one image and one audio file.
    """
    face_result = None
    voice_result = None

    if image:
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is not None:
            results = face_detector.detect_emotion(img)
            if results:
                face = face_detector.select_dominant_face(
                    results, strategy=FACE_SELECTION_STRATEGY)
                summary = face_detector.format_face_summary(face)
                face_state = "confident" if summary["confidence"] >= CONF_THRESHOLD else "uncertain"
                face_result = {
                    "emotion": summary["emotion"],
                    "confidence": summary["confidence"],
                    "state": face_state,
                    "face_count": len(results),
                    "region": summary["region"],
                    "selection_strategy": FACE_SELECTION_STRATEGY,
                }
            else:
                face_result = {
                    "emotion": "no_face",
                    "confidence": 0.0,
                    "state": "no_face",
                    "face_count": 0,
                }

    if audio:
        contents = await audio.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav", mode="wb") as temp_audio:
            temp_audio.write(contents)
            temp_filepath = temp_audio.name

        try:
            # Run CPU-bound librosa analysis in a thread to avoid event-loop starvation
            voice_raw = await asyncio.to_thread(voice_analyzer.predict_emotion, temp_filepath)
        finally:
            if os.path.exists(temp_filepath):
                os.remove(temp_filepath)

        voice_conf = float(voice_raw.get("confidence", 0.0))
        voice_state = "confident" if voice_conf >= CONF_THRESHOLD else "uncertain"
        voice_result = {
            "emotion": voice_raw.get("emotion", "neutral"),
            "confidence": voice_conf,
            "state": voice_state,
            "metrics": voice_raw.get("metrics"),
        }

    fused = fusion_engine.fuse(face_result, voice_result)
    fused_state = "confident" if fused.get(
        "confidence", 0.0) >= CONF_THRESHOLD else "uncertain"

    return {
        "version": API_VERSION,
        "final_emotion": fused.get("final_emotion", fused.get("emotion", "uncertain")),
        "confidence": fused.get("confidence", 0.0),
        "state": fused_state,
        "fused_result": fused,
        "raw_face": face_result,
        "raw_voice": voice_result,
        "fusion": {
            "mode": fused.get("mode", fused.get("fusion_mode", "uncertain")),
            "weights": fused.get("weights", {"face": 0.0, "voice": 0.0}),
            "agreement": fused.get("agreement", False),
            "modality_scores": fused.get("modality_scores", {"face": 0.0, "voice": 0.0}),
        },
    }
