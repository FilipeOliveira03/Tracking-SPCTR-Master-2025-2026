import gradio as gr
import subprocess
import os
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent


def run_pipeline(input_dir, initial_frame, max_frames):
    # 1. Update config.json
    config_path = PROJECT_ROOT / "config.json"

    # Safely load the config
    with open(config_path, "r") as f:
        config = json.load(f)

    config["input_dir"] = input_dir
    config["initial_frame"] = initial_frame if initial_frame.strip() != "" else "None"
    config["max_frames"] = max_frames if max_frames.strip() != "" else "None"

    with open(config_path, "w") as f:
        json.dump(config, f)

    # 2. Run the pipeline ONLY ONCE using the correct executable
    # Use sys.executable to ensure it uses the Conda environment
    cmd = [sys.executable, str(PROJECT_ROOT / "final_inference.py")]
    subprocess.run(cmd, check=True)  # check=True helps debug if the script fails

    # 3. Return the output path
    return str(PROJECT_ROOT / "output" / "predictions_video.mp4")

# 3. Define the Interface
demo = gr.Interface(
    fn=run_pipeline,
    inputs=[
        gr.Textbox(
            label="Input Directory",
            placeholder="/path/to/your/frames",
            value = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/frames/pork_belly/frames'
        ),
        gr.Textbox(
            label="Initial Frame (Optional)",
            placeholder="Leave empty for automatic detection",
            value="2075"

        ),
        gr.Textbox(
            label="Max Frames (Optional)",
            placeholder="Leave empty to process all frames",
            value="350"

        )
    ],
    outputs=gr.Video(label="Processed Tracking Video"),
    title="FixPoint Surgical Tracking",
    description="Enter the path to your surgical frame sequence to generate the tracking map."
)

if __name__ == "__main__":
    demo.launch(share=True)