class MultimodalFusionEngine:
    def __init__(self, face_weight=0.6, voice_weight=0.4, conf_threshold=0.5):
        self.face_weight = face_weight
        self.voice_weight = voice_weight
        self.conf_threshold = conf_threshold

    def _compute_adaptive_weights(self, face_emotion, face_conf, voice_emotion, voice_conf):
        wf, wv = self.face_weight, self.voice_weight

        if face_conf > 0.8:
            wf += 0.15
            wv -= 0.15
        elif voice_conf > 0.8:
            wv += 0.15
            wf -= 0.15

        if face_emotion == voice_emotion:
            wf += 0.05
            wv += 0.05

        if face_conf < self.conf_threshold:
            wf *= 0.5
        if voice_conf < self.conf_threshold:
            wv *= 0.5

        weight_total = max(1e-9, wf + wv)
        return wf / weight_total, wv / weight_total

    def fuse(self, face_result, voice_result):
        # Handle missing modalities elegantly
        if face_result and not voice_result:
            return {
                "emotion": face_result.get("emotion", "neutral"),
                "final_emotion": face_result.get("emotion", "neutral"),
                "confidence": float(face_result.get("confidence", 0.0)),
                "fusion_mode": "face_only",
                "mode": "face_only",
                "agreement": False,
                "weights": {"face": 1.0, "voice": 0.0},
                "modality_scores": {
                    "face": float(face_result.get("confidence", 0.0)),
                    "voice": 0.0,
                },
            }
        if voice_result and not face_result:
            return {
                "emotion": voice_result.get("emotion", "neutral"),
                "final_emotion": voice_result.get("emotion", "neutral"),
                "confidence": float(voice_result.get("confidence", 0.0)),
                "fusion_mode": "voice_only",
                "mode": "voice_only",
                "agreement": False,
                "weights": {"face": 0.0, "voice": 1.0},
                "modality_scores": {
                    "face": 0.0,
                    "voice": float(voice_result.get("confidence", 0.0)),
                },
            }
        if not face_result and not voice_result:
            return {
                "emotion": "uncertain",
                "final_emotion": "uncertain",
                "confidence": 0.0,
                "fusion_mode": "empty",
                "mode": "uncertain",
                "agreement": False,
                "weights": {"face": 0.0, "voice": 0.0},
                "modality_scores": {"face": 0.0, "voice": 0.0},
            }

        f_emo = face_result.get("emotion", "neutral")
        f_conf = float(face_result.get("confidence", 0.0))

        v_emo = voice_result.get("emotion", "neutral")
        v_conf = float(voice_result.get("confidence", 0.0))

        wf, wv = self._compute_adaptive_weights(f_emo, f_conf, v_emo, v_conf)
        f_score = wf * f_conf
        v_score = wv * v_conf
        agreement = f_emo == v_emo

        score_map = {f_emo: f_score}
        score_map[v_emo] = score_map.get(v_emo, 0.0) + v_score

        final_emotion = max(score_map, key=score_map.get)
        final_confidence = float(score_map.get(final_emotion, 0.0))

        if f_conf < self.conf_threshold and v_conf < self.conf_threshold:
            mode = "uncertain"
        elif agreement:
            mode = "agreement"
        elif f_score >= v_score:
            mode = "face_dominant"
        else:
            mode = "voice_dominant"

        return {
            "emotion": final_emotion,
            "final_emotion": final_emotion,
            "confidence": final_confidence,
            "fusion_mode": mode,
            "mode": mode,
            "agreement": agreement,
            "weights": {
                "face": round(wf, 4),
                "voice": round(wv, 4),
            },
            "modality_scores": {
                "face": round(f_score, 4),
                "voice": round(v_score, 4),
            },
        }
