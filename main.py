"""
main.py
==========================================================
CLI entry point for the Indian ANPR pipeline.

Usage:
    python main.py --video path/to/video.mp4

This script only handles argument parsing and kicks off the
pipeline defined in anpr_pipeline.py -- keeping "how to run
this" separate from "what the pipeline actually does".
==========================================================
"""

import argparse
from anpr_pipeline import ANPRPipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="Indian Automatic Number Plate Recognition (ANPR) pipeline "
                    "using YOLO26s + custom plate model + SORT + EasyOCR."
    )
    parser.add_argument(
        "--video", type=str, required=True,
        help="Path to the input video file (or 0 for webcam)."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Allow "0" to mean "default webcam" for live testing
    video_source = 0 if args.video == "0" else args.video

    pipeline = ANPRPipeline()
    pipeline.run(video_source)


if __name__ == "__main__":
    main()
