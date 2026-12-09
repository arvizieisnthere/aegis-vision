
import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "validation"

HUMAN_THRESHOLD = 0.80
LIVE_THRESHOLD = 0.75
MIN_FACE_SIZE = 60


class FaceValidator:

    def __init__(self):

        self.human_detector = cv2.FaceDetectorYN.create(
            str(MODEL_DIR / "yunet.onnx"),
            "",
            (320, 320),
            HUMAN_THRESHOLD,
            0.3,
            1000
        )

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1

        self.spoof_model = ort.InferenceSession(
            str(MODEL_DIR / "minifasnet.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )

        self.input_name = (
            self.spoof_model.get_inputs()[0].name
        )

    def crop_face(self, frame, bbox, scale):

        x1, y1, x2, y2 = bbox
        height, width = frame.shape[:2]

        box_w = x2 - x1
        box_h = y2 - y1

        scale = min(
            scale,
            width / box_w,
            height / box_h
        )

        crop_w = max(1, int(box_w * scale))
        crop_h = max(1, int(box_h * scale))

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        left = max(
            0, min(int(cx - crop_w / 2), width - crop_w)
        )

        top = max(
            0, min(int(cy - crop_h / 2), height - crop_h)
        )

        crop = frame[
            top:top + crop_h,
            left:left + crop_w
        ]

        return crop, left, top

    def is_human(self, frame, bbox):

        crop, left, top = self.crop_face(
            frame, bbox, 1.5
        )

        if crop.size == 0:
            return False

        height, width = crop.shape[:2]

        self.human_detector.setInputSize(
            (width, height)
        )

        _, faces = self.human_detector.detect(crop)

        if faces is None:
            return False

        x1, y1, x2, y2 = bbox

        for face in faces:

            fx, fy, fw, fh = face[:4]

            cx = left + fx + fw / 2
            cy = top + fy + fh / 2

            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return True

        return False

    def check_liveness(self, frame, bbox):

        crop, _, _ = self.crop_face(
            frame, bbox, 2.7
        )

        if crop.size == 0:
            return 0.0

        crop = cv2.resize(crop, (80, 80))

        tensor = crop.astype(np.float32)
        tensor = tensor.transpose(2, 0, 1)
        tensor = np.expand_dims(tensor, axis=0)

        logits = self.spoof_model.run(
            None,
            {self.input_name: tensor}
        )[0][0]

        exp = np.exp(logits - np.max(logits))
        probabilities = exp / exp.sum()

        return float(probabilities[1])

    def validate(self, frame, bbox):

        x1, y1, x2, y2 = bbox

        if min(x2 - x1, y2 - y1) < MIN_FACE_SIZE:
            return False, 0.0, "Face too small"

        if not self.is_human(frame, bbox):
            return False, 0.0, "Human not verified"

        live_score = self.check_liveness(
            frame, bbox
        )

        if live_score < LIVE_THRESHOLD:
            return False, live_score, "Spoof or uncertain"

        return True, live_score, "Valid face"

    def process(self, frame, prediction):

        annotated = frame.copy()
        valid_count = 0

        height, width = frame.shape[:2]

        for box in prediction.boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            bbox = (x1, y1, x2, y2)

            valid, live_score, reason = self.validate(
                frame, bbox
            )

            if not valid:
                continue

            valid_count += 1

            confidence = float(box.conf[0])

            label = (
                f"Human {confidence:.0%} "
                f"| Live {live_score:.0%}"
            )

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (80, 200, 100),
                2
            )

            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (80, 200, 100),
                2
            )

        return annotated, valid_count
