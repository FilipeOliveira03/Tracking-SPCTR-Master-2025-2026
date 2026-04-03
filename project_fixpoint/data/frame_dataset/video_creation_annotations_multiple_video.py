import cv2
import os
import pandas as pd

type_tumor_list = ['large_round_specimen', 'small_specimen']
number_video_list = ['0', '1', '2', '3']

fps = 30

for tumor_type in type_tumor_list:
    for video_num in number_video_list:
        print(f"\n--- Processing: {tumor_type} | Vídeo {video_num} ---")

        probe_frames_folder = f'/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/frames/{tumor_type}/raw_video_frames/{video_num}'
        output_video_path = f'/home/student/pythonproject_sem2/project_fixpoint/data/video/annotated/{tumor_type}/tracking_{tumor_type}_{video_num}.mp4'

        csv_path = f'/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/spctr_stenden_auto_annotations/{tumor_type}/{video_num}/tracking_points.csv'

        if not os.path.exists(probe_frames_folder):
            print(f"️ No frame file found, skipping: {probe_frames_folder}")
            continue

        if not os.path.exists(csv_path):
            print(f"No frame file found, skipping: {csv_path}")
            continue

        output_dir = os.path.dirname(output_video_path)
        os.makedirs(output_dir, exist_ok=True)

        df_tracking = pd.read_csv(csv_path)
        df_tracking.columns = df_tracking.columns.str.strip()

        start_frame = df_tracking['frame'][0]

        frame_files = sorted([f for f in os.listdir(probe_frames_folder) if f.endswith('.jpg')])

        frame_files = frame_files[start_frame:]

        first_frame = cv2.imread(os.path.join(probe_frames_folder, frame_files[0]))

        height, width, layers = first_frame.shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        print("Generating")

        # Gerar os frames do vídeo
        for idx, filename in enumerate(frame_files, start=start_frame):
            img = cv2.imread(os.path.join(probe_frames_folder, filename))

            if img is None:
                continue

            points = df_tracking[df_tracking['frame'] == idx]

            for _, row in points.iterrows():
                # 0: Not in frame, 1: Occluded, 2: Visible
                if row['visibility'] == 2:
                    cv2.circle(img, (int(row['x']), int(row['y'])), 5, (0, 255, 0), -1)  # Verde
                elif row['visibility'] == 1:
                    cv2.circle(img, (int(row['x']), int(row['y'])), 5, (0, 255, 255), -1)  # Amarelo

            video.write(img)

        video.release()
        print(f"Saved on: {output_video_path}")

print("All done")