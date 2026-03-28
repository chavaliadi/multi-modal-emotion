import cv2
from deepface import DeepFace


class EmotionDetector:
    def __init__(self):
        pass

    def detect_emotion(self, img_path_or_array, backend='mtcnn'):
        """
        Detects emotion from an image or frame.
        Returns a list of dictionaries with bounding box, emotion logic, etc.
        """
        try:
            results = DeepFace.analyze(img_path_or_array, actions=[
                                       'emotion'], enforce_detection=False, detector_backend=backend)
            if not isinstance(results, list):
                results = [results]

            # Add normalized emotion confidence to each face result
            for face in results:
                if 'dominant_emotion' in face and 'emotion' in face:
                    dom = face['dominant_emotion']
                    # deepface emotion scores are percentages summing to ~100
                    face['emotion_confidence'] = face['emotion'].get(
                        dom, 0.0) / 100.0

            return results
        except Exception as e:
            print(f"Error during emotion detection: {e}")
            return []

    def select_dominant_face(self, faces, strategy="largest"):
        """
        Select a dominant face from a list using spatial or confidence priority.
        """
        if not faces:
            return None

        if strategy == "confidence":
            return max(faces, key=lambda f: float(f.get("emotion_confidence", 0.0)))

        # Default strategy: largest bounding-box area as user relevance proxy.
        def face_area(face):
            region = face.get("region") or {}
            return int(region.get("w", 0)) * int(region.get("h", 0))

        return max(faces, key=face_area)

    def format_face_summary(self, face):
        """
        Create a normalized face payload for API responses.
        """
        if not face:
            return None

        region = face.get("region") or {}
        area = int(region.get("w", 0)) * int(region.get("h", 0))
        return {
            "emotion": face.get("dominant_emotion", "neutral"),
            "confidence": float(face.get("emotion_confidence", 0.0)),
            "region": region,
            "area": area,
        }

    def draw_annotations(self, img, results):
        """
        Draws bounding boxes and emotion labels on the image.
        """
        for face in results:
            if 'region' in face and 'dominant_emotion' in face:
                region = face['region']
                x, y, w, h = region['x'], region['y'], region['w'], region['h']
                emotion = face['dominant_emotion']

                # Draw box
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                # Draw text
                cv2.putText(img, emotion, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        return img
