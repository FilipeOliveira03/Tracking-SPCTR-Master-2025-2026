# FixPoint Inference Pipeline

This tool automatically tracks a surgical probe across video frames — detecting when it touches tissue, marking its path, and handling situations where it passes over previous marks.

---

## What it does

- **Starts on its own** — no need to manually tell it when the probe appears in the video.
- **Only marks tissue contact** — points are only placed when the probe is actually touching tissue, not when it's in the air or over the background.
- **Handles overlaps** — if the probe passes over a previous mark, that mark hides until it's visible again.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Setup

**1. Add the model files**

Place the downloaded model folders in the project root:
- `/segmentation_model/`
- `/probe_tip/`
- `/tapnext_model/`

**2. Edit `config.json`**

Open `config.json` and adjust these settings:

- `input_dir` — folder with your video frames
- `max_frames` — how many frames to process (leave as `null` to process everything)

---

## Running

```bash
python final_inference.py
```

Results are saved automatically to the `/output` folder:

- `predictions_video.mp4` — the video with tracking overlaid
- `predictions_video_predictions.csv` — the raw tracking data

---

## Notes

- If you have a GPU, it will be used automatically. No extra configuration needed.
- Output files are always saved to `/output` — you don't need to set any paths manually.