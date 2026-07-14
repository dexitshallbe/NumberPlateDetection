"""
config.py
==========================================================
Central configuration for the Indian ANPR pipeline.

Keeping every tunable constant in one place makes the rest of
the codebase easier to read (no "magic numbers" scattered
around) and easier to tune for a new camera / video source.
==========================================================
"""

import os

# ----------------------------------------------------------
# 1. MODEL PATHS
# ----------------------------------------------------------
# Pretrained general-purpose YOLO26s model -> used ONLY to detect
# "car / vehicle" so we know when to bother running the (more
# expensive) plate detector.
VEHICLE_MODEL_PATH = "yolo26s.pt"

# Your custom-trained YOLO26s model -> trained specifically to
# detect "number plate" as a class on top of a vehicle crop.
PLATE_MODEL_PATH = "my_model.pt"

# ----------------------------------------------------------
# 2. COCO CLASS IDS FOR VEHICLES (pretrained model)
# ----------------------------------------------------------
# Standard COCO class indices. We treat any of these as a
# "vehicle" worth checking for a number plate.
VEHICLE_CLASS_IDS = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# ----------------------------------------------------------
# 3. DETECTION THRESHOLDS
# ----------------------------------------------------------
VEHICLE_CONF_THRESHOLD = 0.45   # min confidence to accept a vehicle detection
PLATE_CONF_THRESHOLD = 0.40     # min confidence to accept a plate detection
IOU_THRESHOLD = 0.45            # NMS IoU threshold used by both YOLO models

# ----------------------------------------------------------
# 4. SORT TRACKER SETTINGS
# ----------------------------------------------------------
SORT_MAX_AGE = 30       # frames a track survives without a matching detection
SORT_MIN_HITS = 3       # detections needed before a track is confirmed
SORT_IOU_THRESHOLD = 0.3  # IoU threshold for matching detections -> tracks

# ----------------------------------------------------------
# 5. OCR / PLATE TEXT SETTINGS
# ----------------------------------------------------------
OCR_LANGUAGES = ["en"]          # EasyOCR language list
OCR_GPU = False                 # set True if a CUDA GPU is available
OCR_MIN_TEXT_CONF = 0.35        # discard OCR guesses below this confidence

# Indian number plate regex (standard format, e.g. "PB10AB1234").
# Format: 2 letters (state) + 1-2 digits (RTO code) + 1-3 letters
# (series) + 4 digits (unique number). We validate/clean OCR
# output against this so junk text doesn't pollute the database.
INDIAN_PLATE_REGEX = r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$"

# ----------------------------------------------------------
# 6. TRACK "ALREADY SCANNED" LOGIC
# ----------------------------------------------------------
# Once a tracked vehicle has produced ONE accepted plate reading,
# we mark that track ID as "done" so we never re-run detection/OCR
# for the same physical vehicle again while it stays in frame.
# If you want to allow periodic re-confirmation, set this to a
# frame-count cooldown instead of a permanent flag.
RESCAN_COOLDOWN_FRAMES = None  # None => scan a track only once ever

# ----------------------------------------------------------
# 7. DATABASE SETTINGS
# ----------------------------------------------------------
DB_PATH = os.path.join(os.path.dirname(__file__), "anpr_records.db")
DB_TABLE_NAME = "plate_records"

# ----------------------------------------------------------
# 8. MISC / I-O
# ----------------------------------------------------------
SNAPSHOT_DIR = os.path.join(os.path.dirname(__file__), "snapshots")
SAVE_SNAPSHOTS = True     # save annotated snapshots of accepted plates to disk
DISPLAY_VIDEO = True      # show a live cv2 window while processing
