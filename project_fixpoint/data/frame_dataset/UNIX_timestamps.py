import os
import json
import pandas as pd
import cv2
import matplotlib.pyplot as plt

base_dir = "/media/public_data/datasets/internal/image/tracking/FixPoint/CONFIDENTIAL_spctr_first-annotated-data_19-02-26/data"
frames_dir = "/media/public_data/datasets/internal/image/tracking/FixPoint/CONFIDENTIAL_spctr_first-annotated-data_19-02-26/frames"
annotations_dir = os.path.join(base_dir, "annotations")
csv_path = os.path.join(base_dir, "tracking_points.csv")

df_tracking = pd.read_csv(csv_path)

def load_dataset():
    all_frames = sorted([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])
    all_jsons = sorted([f for f in os.listdir(annotations_dir) if f.endswith('.json')])
    df_tracking = pd.read_csv(csv_path)


    return all_frames, all_jsons, df_tracking


def get_frame_data(index, all_frames, all_jsons, df_tracking):

    frame_name = all_frames[index]
    json_name = frame_name.replace('.jpg', '.json')

    img_path = os.path.join(frames_dir, frame_name)
    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    json_path = os.path.join(annotations_dir, json_name)
    with open(json_path, 'r') as f:
        full_annotation = json.load(f)

    frame_points = df_tracking[df_tracking['frame'] == index]

    return image, full_annotation, frame_points


frames, jsons, df = load_dataset()

img, annotation, points = get_frame_data(0, frames, jsons, df)


plt.figure(figsize=(12, 7))
plt.imshow(img)

for _, row in points.iterrows():
    if row['visibility'] > 0:
        color = 'lime' if row['visibility'] == 2 else 'yellow'
        plt.scatter(row['x'], row['y'], c=color, s=40, edgecolors='black')

plt.axis('off')
plt.show()