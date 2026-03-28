import json
import os
from datetime import datetime


class EmotionLogger:
    def __init__(self, log_dir="data/sessions"):
        self.log_dir = log_dir
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)

        self.session_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.log_file = os.path.join(
            self.log_dir, f"session_{self.session_id}.json")
        self.logs = []
        self.event_id = 0
        self.started_at = datetime.now().isoformat()
        self.schema_version = "2.1"

    def log_event(
        self,
        final_emotion,
        final_confidence,
        source="face",
        state="confident",
        face_emotion=None,
        face_conf=None,
        voice_emotion=None,
        voice_conf=None,
        face_count=None,
        metadata=None,
    ):
        self.event_id += 1
        event = {
            "version": self.schema_version,
            "session_id": self.session_id,
            "event_id": self.event_id,
            "timestamp": datetime.now().isoformat(),
            "source": source,
            "state": state,
            "face_emotion": face_emotion,
            "voice_emotion": voice_emotion,
            "final_emotion": final_emotion,
            "face_conf": round(float(face_conf), 4) if face_conf is not None else None,
            "voice_conf": round(float(voice_conf), 4) if voice_conf is not None else None,
            "final_conf": round(float(final_confidence), 4),
            "face_count": face_count,
            "metadata": metadata or {},
        }
        self.logs.append(event)

        # Dump to disk periodically
        if len(self.logs) % 10 == 0:
            self._write_to_disk()

    def _write_to_disk(self):
        payload = {
            "version": self.schema_version,
            "session_id": self.session_id,
            "started_at": self.started_at,
            "ended_at": datetime.now().isoformat(),
            "events": self.logs,
        }
        with open(self.log_file, "w") as f:
            json.dump(payload, f, indent=2)

    def flush_on_disconnect(self):
        self._write_to_disk()
