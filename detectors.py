"""
detectors.py
==========================================================
Wraps the two YOLO models used in the pipeline:

  1. VehicleDetector -> pretrained YOLO26s ("yolo26s.pt")
     Detects generic vehicles (car/bus/truck/motorcycle) in
     the full video frame.

  2. PlateDetector -> your custom-trained YOLO26s ("my_model.pt")
     Runs ONLY on the cropped vehicle image and detects the
     number plate region inside it.

Keeping these as two small, separate classes means each model
can be swapped, retrained, or reused independently.
==========================================================
"""

from ultralytics import YOLO
import numpy as np

import config


class VehicleDetector:
    """Detects vehicles (car/bus/truck/motorcycle) in a full frame."""

    def __init__(self, model_path=config.VEHICLE_MODEL_PATH):
        self.model = YOLO(model_path)

    def detect(self, frame):
        """
        Runs detection on a full BGR frame.

        Returns:
            np.ndarray of shape (N, 5) -> [x1, y1, x2, y2, confidence]
            One row per detected vehicle (any class in VEHICLE_CLASS_IDS).
        """
        results = self.model.predict(
            source=frame,
            conf=config.VEHICLE_CONF_THRESHOLD,
            iou=config.IOU_THRESHOLD,
            verbose=False,
        )[0]

        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in config.VEHICLE_CLASS_IDS:
                continue  # skip non-vehicle classes (person, traffic light, etc.)
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            detections.append([x1, y1, x2, y2, conf])

        if not detections:
            return np.empty((0, 5))
        return np.array(detections)


class PlateDetector:
    """Detects the number-plate region inside a cropped vehicle image."""

    def __init__(self, model_path=config.PLATE_MODEL_PATH):
        self.model = YOLO(model_path)

    def detect(self, vehicle_crop):
        """
        Runs the custom plate-detection model on a cropped vehicle image.

        Returns:
            Best plate bbox as [x1, y1, x2, y2, confidence] (relative to
            the CROP, not the full frame), or None if no plate found.
            If multiple plates are detected (e.g. front + rear visible),
            the highest-confidence one is returned.
        """
        if vehicle_crop is None or vehicle_crop.size == 0:
            return None

        results = self.model.predict(
            source=vehicle_crop,
            conf=config.PLATE_CONF_THRESHOLD,
            iou=config.IOU_THRESHOLD,
            verbose=False,
        )[0]

        best_box = None
        best_conf = -1.0
        for box in results.boxes:
            conf = float(box.conf[0])
            if conf > best_conf:
                best_conf = conf
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                best_box = [x1, y1, x2, y2, conf]

        return best_box
