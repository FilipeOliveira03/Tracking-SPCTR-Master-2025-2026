"""
Demo script: run ProbeTracker on a video or folder of images.

    python demo.py --input path/to/video.mp4
    python demo.py --input path/to/frames/ --live
    python demo.py --input path/to/video.mp4 --threshold 0.4 --no-save
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2

from probe_tracker import ProbeTracker

# Paths to bundled ONNX models, relative to this script.
_SCRIPT_DIR = Path(__file__).parent
DET_ONNX = str(_SCRIPT_DIR / "models" / "rfdetr_nano.onnx")
KP_ONNX = str(_SCRIPT_DIR / "models" / "efficientnet_b0_heatmap.onnx")


def draw_tip(frame, tip_x, tip_y):
    """Draw crosshair + coordinate label at the detected tip."""
    cx, cy = int(tip_x), int(tip_y)
    cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)
    cv2.circle(frame, (cx, cy), 10, (255, 255, 255), 2)
    cv2.line(frame, (cx - 20, cy), (cx + 20, cy), (0, 0, 255), 2)
    cv2.line(frame, (cx, cy - 20), (cx, cy + 20), (0, 0, 255), 2)
    cv2.putText(frame, f"({cx}, {cy})", (cx + 15, cy - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)


def frame_iter(source: Path):
    """Yield (frame_name, bgr_frame) from a video file or image directory."""
    if source.is_dir():
        paths = sorted(p for p in source.iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not paths:
            print(f"No images found in {source}")
            sys.exit(1)
        for p in paths:
            frame = cv2.imread(str(p))
            if frame is not None:
                yield p.name, frame
    else:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            print(f"Failed to open: {source}")
            sys.exit(1)
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            yield f"frame_{idx:06d}", frame
            idx += 1
        cap.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe tip detection demo using RF-DETR nano + EfficientNet-B0."
    )
    parser.add_argument("--input", "-i", required=True,
                        help="Video file or directory of images.")
    parser.add_argument("--threshold", "-t", type=float, default=0.5,
                        help="Detection confidence threshold (default: 0.5).")
    parser.add_argument("--live", action="store_true",
                        help="Show live preview window.")
    parser.add_argument("--save", action=argparse.BooleanOptionalAction, default=True,
                        help="Write results CSV next to input (default: on). Use --no-save to disable.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = Path(args.input)

    tracker = ProbeTracker(
        det_engine_path=None,
        det_onnx_path=DET_ONNX,
        kp_engine_path=None,
        kp_onnx_path=KP_ONNX,
        crop_padding=0.2,
    )
    print("Warming up models...")
    tracker.warmup()
    print("Ready.\n")

    if args.live:
        cv2.namedWindow("ProbeTracker", cv2.WINDOW_NORMAL)

    # Determine CSV output path.
    csv_path = None
    csv_writer = None
    csv_file = None
    if args.save:
        if source.is_dir():
            csv_path = source.parent / f"{source.name}_results.csv"
        else:
            csv_path = source.with_suffix(".results.csv")
        csv_file = open(csv_path, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame", "tip_x", "tip_y", "detected"])

    for frame_name, frame in frame_iter(source):
        tip_x, tip_y = tracker.predict(frame, threshold=args.threshold)

        if csv_writer is not None:
            detected = tip_x is not None
            csv_writer.writerow([
                frame_name,
                round(tip_x, 2) if detected else "",
                round(tip_y, 2) if detected else "",
                detected,
            ])

        if args.live:
            display = frame.copy()
            if tip_x is not None:
                draw_tip(display, tip_x, tip_y)
            else:
                cv2.putText(display, "No detection", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            cv2.imshow("ProbeTracker", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if csv_file is not None:
        csv_file.close()
        print(f"Results saved to: {csv_path}")

    if args.live:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
