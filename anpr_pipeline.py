"""
anpr_pipeline.py
==========================================================
The main orchestrator. Ties together:

    video frame
        -> VehicleDetector (pretrained YOLO26s)
        -> Sort tracker (assigns/maintains vehicle track IDs)
        -> for each NEW / not-yet-scanned track:
               -> crop vehicle -> PlateDetector (my_model.pt)
               -> crop plate   -> PlateOCR (EasyOCR)
               -> if valid Indian plate text -> DatabaseManager

This module contains no model-specific code itself -- it only
sequences calls to the other modules, which keeps it short and
easy to follow.
==========================================================
"""

import os
import cv2
import numpy as np

import config
from detectors import VehicleDetector, PlateDetector
from plate_ocr import PlateOCR
from db_manager import DatabaseManager
from sort_tracker import Sort


class ANPRPipeline:
    def __init__(self):
        print("[INIT] Loading vehicle detector (pretrained YOLO26s)...")
        self.vehicle_detector = VehicleDetector()

        print("[INIT] Loading custom plate detector (my_model.pt)...")
        self.plate_detector = PlateDetector()

        print("[INIT] Loading EasyOCR reader...")
        self.ocr = PlateOCR()

        print("[INIT] Connecting to SQLite database...")
        self.db = DatabaseManager()

        print("[INIT] Setting up SORT tracker...")
        self.tracker = Sort(
            max_age=config.SORT_MAX_AGE,
            min_hits=config.SORT_MIN_HITS,
            iou_threshold=config.SORT_IOU_THRESHOLD,
        )

        if config.SAVE_SNAPSHOTS:
            os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)

    # ------------------------------------------------------
    # Helper: safely crop a bbox out of a frame, clamped to bounds
    # ------------------------------------------------------
    @staticmethod
    def _safe_crop(frame, x1, y1, x2, y2):
        h, w = frame.shape[:2]
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2]

    # ------------------------------------------------------
    # Core per-track processing: try to detect + read the plate
    # ------------------------------------------------------
    def _process_new_vehicle(self, frame, track):
        """
        Runs the plate-detection + OCR sub-pipeline on a single
        tracked vehicle. Saves an accepted result to the database
        and marks the track as scanned so it won't be reprocessed.
        """
        x1, y1, x2, y2 = track.get_state()[0]
        vehicle_crop = self._safe_crop(frame, x1, y1, x2, y2)
        if vehicle_crop is None:
            return

        # --- Step 3: custom model detects plate inside vehicle crop ---
        plate_box = self.plate_detector.detect(vehicle_crop)
        if plate_box is None:
            return  # no plate found this frame; try again next frame

        px1, py1, px2, py2, plate_conf = plate_box
        plate_crop = self._safe_crop(vehicle_crop, px1, py1, px2, py2)
        if plate_crop is None:
            return

        # --- Step 4: OCR extracts + validates Indian plate text ---
        plate_text, ocr_conf = self.ocr.read_plate(plate_crop)
        if plate_text is None:
            return  # OCR text didn't pass validation; try again next frame

        # --- Success: persist to DB and lock this track as "done" ---
        timestamp = self.db.save_plate_record(track.id, plate_text, ocr_conf)
        track.plate_scanned = True
        track.plate_text = plate_text

        print(f"[MATCH] Track #{track.id} -> {plate_text} "
              f"(OCR conf: {ocr_conf:.2f}) @ {timestamp}")

        if config.SAVE_SNAPSHOTS:
            snapshot_path = os.path.join(
                config.SNAPSHOT_DIR, f"track{track.id}_{plate_text}.jpg"
            )
            cv2.imwrite(snapshot_path, plate_crop)

    # ------------------------------------------------------
    # Draw bounding boxes + labels for visual debugging
    # ------------------------------------------------------
    @staticmethod
    def _annotate_frame(frame, tracks):
        for trk in tracks:
            x1, y1, x2, y2 = trk.get_state()[0].astype(int)
            color = (0, 255, 0) if trk.plate_scanned else (0, 165, 255)
            label = trk.plate_text if trk.plate_scanned else f"ID {trk.id} (scanning...)"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame

    # ------------------------------------------------------
    # Public entry point: process an entire video file
    # ------------------------------------------------------
    def run(self, video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break  # end of video
            frame_idx += 1

            # --- Step 2: pretrained model detects all vehicles in frame ---
            vehicle_detections = self.vehicle_detector.detect(frame)

            # --- Step 5: SORT assigns/maintains track IDs across frames ---
            tracks = self.tracker.update(vehicle_detections)

            # --- Steps 3+4: for every track NOT yet scanned, try to read its plate ---
            for track in tracks:
                if not track.plate_scanned:
                    self._process_new_vehicle(frame, track)

            if config.DISPLAY_VIDEO:
                annotated = self._annotate_frame(frame.copy(), tracks)
                cv2.imshow("Indian ANPR Pipeline", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        cap.release()
        if config.DISPLAY_VIDEO:
            cv2.destroyAllWindows()

        print(f"\n[DONE] Processed {frame_idx} frames.")
        self._print_summary()

    def _print_summary(self):
        records = self.db.fetch_all_records()
        print(f"[SUMMARY] {len(records)} plate record(s) stored in {config.DB_PATH}")
        for row in records[:20]:
            _, track_id, plate_number, confidence, timestamp = row
            print(f"  - Track {track_id}: {plate_number} "
                  f"(conf {confidence:.2f}) at {timestamp}")
