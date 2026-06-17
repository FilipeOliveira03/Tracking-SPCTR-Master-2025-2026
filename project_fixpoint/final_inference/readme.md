# FixPoint Inference Pipeline

This tool automatically tracks a surgical probe across video frames — detecting when the probe is around the tissue, marking its path, and handling situations where it passes over previous marks.

## What it does

- **Powered by TAPNext++** — runs the TAPNext++ model to perform the complete, frame-by-frame tracking of the probe and all dropped points throughout the entire video.
- **Starts on its own** — no need to manually tell it when the probe appears in the video (unless you choose to set an initial frame manually).
- **Tissue mask filtering** — points are placed whenever the probe tip is detected inside the tissue segmentation mask (ignoring the general background).
  > **Note:** Due to the lack of a dedicated model to identify actual physical contact, the pipeline relies on this 2D visual overlap. This means it may drop points if the probe is hovering over the tissue, even if it hasn't physically touched it.

---

## Data Format Requirements

Before running the pipeline, ensure your input data is correctly formatted:

- **Video Frames:** The input directory must contain extracted video frames. Supported formats are `.jpg`, `.jpeg`, and `.png`.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Setup

### 1. Gather and Add the Model Files

The pipeline requires pre-trained model weights to function.

- **Type of models required:** Both the segmentation model and the tracking model must be in `.pth` format.

Once downloaded, place the model files into their respective folders in the project root:

| Folder | Contents |
|---|---|
| `/segmentation_model/` | Your segmentation model (`.pth` format) |
| `/probe_tip/` | Your probe tip detection model |
| `/tapnext_model/` | Your TAPNext++ tracking model (`.pth` format) |

### 2. Edit `config.json`

Open `config.json` and adjust these settings:

| Key | Description |
|---|---|
| `input_dir` | Folder with your video frames |
| `initial_frame` | Frame index where the probe starts. Set to `"None"` (with quotes) to detect automatically |
| `max_frames` | How many frames to process. Set to `"None"` (with quotes) to process the entire video |

---

## Known Limitations & Manual Override

Currently, the pipeline lacks a dedicated classification model to explicitly detect when the probe is physically touching the tissue. Unfortunately, this model was not received in time to be implemented into the final pipeline.

Because of this limitation, relying entirely on the automatic start might result in points being scattered over the tissue before the probe has actually made contact. To prevent this, a manual override was introduced: you can manually identify the exact moment of touch and set that specific frame number as the `initial_frame` in your `config.json`.

---

## Running

```bash
python final_inference.py
```

Results are saved automatically to the `/output` folder:

| File | Description |
|---|---|
| `predictions_video.mp4` | The video with tracking overlaid |
| `predictions_video_predictions.csv` | The raw tracking data |

---

## Notes

- If you have a GPU, it will be used automatically. No extra configuration needed.
- Output files are always saved to `/output` — you don't need to set any paths manually.

---

## Full Setup & Execution (Linux)

If you are on a Linux system and prefer to set up and run the entire pipeline from scratch within an isolated environment, use the following commands:

```bash
unzip final_inference.zip
cd final_inference
conda create -n fixpoint_env python=3.11 -y
conda activate fixpoint_env
pip install -r requirements.txt
python final_inference.py
```