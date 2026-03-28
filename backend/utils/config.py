import os


API_VERSION = os.getenv("MEIP_API_VERSION", "v2.1")
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.5"))
FACE_SELECTION_STRATEGY = os.getenv(
    "FACE_SELECTION_STRATEGY", "largest").lower()
STALE_FRAME_THRESHOLD = int(os.getenv("STALE_FRAME_THRESHOLD", "8"))
