# Indian ANPR Pipeline (YOLO26s + SORT + EasyOCR)

An end-to-end Automatic Number Plate Recognition system for Indian
vehicle registration plates, built from modular, independently
testable components.

## Pipeline overview

```
video frame
    │
    ▼
VehicleDetector (pretrained yolo26s.pt)  -- finds car/bus/truck/bike
    │
    ▼
Sort tracker  -- assigns a stable track ID, so each physical
    │            vehicle is only scanned ONCE
    ▼
PlateDetector (my_model.pt, custom-trained)  -- finds the plate
    │                                           inside the vehicle crop
    ▼
PlateOCR (EasyOCR + Indian-format cleanup/validation)
    │
    ▼
DatabaseManager (SQLite, IST timestamps)  -- persists the result
```

## Project structure

| File               | Responsibility                                            |
|--------------------|-------------------------------------------------------------|
| `config.py`        | All tunable constants (paths, thresholds, DB settings)     |
| `sort_tracker.py`  | SORT algorithm (Kalman filter + Hungarian matching)         |
| `detectors.py`     | `VehicleDetector` (pretrained) and `PlateDetector` (custom) |
| `plate_ocr.py`     | EasyOCR wrapper + Indian plate format correction/validation |
| `db_manager.py`    | SQLite persistence with IST timestamps                     |
| `anpr_pipeline.py` | Orchestrates all modules frame-by-frame                    |
| `main.py`          | CLI entry point                                             |

## Setup

Create a virtual environment in the project root folder and install the requirements by running:

```bash
pip install -r requirements.txt
```

You need two model weight files in the project root:
- `yolo26s.pt` — the standard pretrained YOLO26s checkpoint (auto-downloads
  via `ultralytics` on first run if not present locally).
- `my_model.pt` — **your custom-trained** YOLO26s model, trained to detect
  a single class: the number plate region. Train this using the
  `ultralytics` CLI/API on an annotated Indian license-plate dataset,
  e.g.:
  ```bash
  yolo detect train data=plates.yaml model=yolo26s.pt epochs=100 name=my_model
  ```
  then copy the resulting `best.pt` into this folder and rename it
  `my_model.pt`.

## Running

```bash
python main.py --video path/to/traffic_video.mp4
# or, for a live webcam feed:
python main.py --video 0
```

Press `q` in the video window to stop early.

## Output

- **SQLite database**: `anpr_records.db` (table `plate_records`), with
  columns `id, track_id, plate_number, confidence, timestamp_ist`.
- **Snapshots** (optional, `config.SAVE_SNAPSHOTS=True`): cropped plate
  images saved to `snapshots/`, named `track{ID}_{PLATE}.jpg`.

## Notes on the "don't rescan the same car" logic

Each `KalmanBoxTracker` (one per tracked vehicle) carries a
`plate_scanned` flag. Once a valid Indian-format plate string is
successfully read for a track, that flag is set to `True` and the
pipeline skips running the plate detector/OCR for that track ID again
— even though the vehicle keeps being tracked (and drawn on screen)
for the rest of its time in frame. See `config.RESCAN_COOLDOWN_FRAMES`
if you'd rather allow periodic re-confirmation instead of a one-time
scan.

## Tuning tips

- If plates aren't being detected, lower `PLATE_CONF_THRESHOLD` in
  `config.py`.
- If the same vehicle gets assigned multiple track IDs (flickering),
  increase `SORT_MAX_AGE` or lower `SORT_IOU_THRESHOLD`.
- If OCR text is consistently wrong in the same character position,
  extend the confusion tables in `plate_ocr.py`.
