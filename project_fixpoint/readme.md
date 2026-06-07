# FixPoint Project: TAPNext++ Guide

## Introduction
This project has a research focus. It contains all the tests and training sessions I did to teach the TAPNext++ model to track objects better (including my approach of keeping the coordinate prediction head frozen). This document is a simple guide to help you find what you need in each folder without getting lost.

## Folder Guide

Here is a quick breakdown of what is inside each folder and what it does.

### `data/`
Everything related to handling images and videos.
* **`augmentations/`**: Code to test and see what happens when we augment the images (like rolling them) before feeding them to the model.
* **`frame_dataset/`**: Scripts that take our raw frames and turn them into videos.
* **`tapvid_davis/`**: A folder to look at the original videos that the creators of the TAPNext model used.
* **`video/`**: All the output videos I created on the virtual machine. It includes videos with markers, videos without markers, tracking results, and side-by-side comparisons of the original model versus my trained one.

### `evaluation/`
Scripts to test how good the model actually is.
* Contains the code used to check how well my trained model tracks the exact tip of the probe compared to the real, correct data. 
* It calculates scores like Occlusion Accuracy (when the probe is hidden), Position Accuracy, and Average Jaccard.

### `final_inference/`
The files needed for the final, working version of the project.
* **`final_inference` script**: The main code that runs the whole final tracking process from start to finish.
* **`output/`**: The folder where the final results and videos are saved.
* **`probe_tip/`**: The model used specifically to find the tip of the probe.
* **`segmentation/`**: The model that highlights and separates the objects from the background.
* **`tapnext_model/`**: My final, trained version of the TAPNext model.

### `logs/`
* Text files that automatically record everything that happened during the model's training, so we can look back at the history and see how it went.

### `models/`
The brain of the project and different versions of the code.
* **`changing_layers_tapnext/`**: Code where I tried adding a new layer to the model while keeping the rest of the network locked.
* **`fine_tuning_tap_next/`**: All the code, training, and tests I did when unlocking the network so it could learn new things.
* **`tap_next/`**: Files to run the original base model, the newly trained models, and compare how they perform.

### Key Files
* **`path`**: A text file that acts as a map. It has a list of shortcuts to important folders on the virtual machine (like where images and models are saved).
* **`script_bash_train_models`**: A super helpful script that lets me line up several model training tasks. It runs them one after another automatically, allowing the virtual machine to do all the hard work even when my laptop is turned off.