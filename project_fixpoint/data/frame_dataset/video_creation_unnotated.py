import os

import cv2

tissue_type = ['large_round_specimen', 'small_specimen']
number_video = ['0','1','2','3']

type_tissue_path = tissue_type[0]
number_video_path = number_video[1]


for tissue in tissue_type:
    for number in number_video:

        type_tissue_path = tissue
        number_video_path = number

        frames_dir = f'/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/frames/{type_tissue_path}/raw_video_frames/{number_video_path}'
        output_video = f'/home/student/pythonproject_sem2/project_fixpoint/data/video/unannotated/{type_tissue_path}/{number_video_path}.mp4'

        fps = 30
        try:
            frame_files = sorted([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])
        except:
            print(f'Could not open {type_tissue_path}, video {number_video_path}')
            continue

        first_frame = cv2.imread(os.path.join(frames_dir, frame_files[0]))
        height, width, layers = first_frame.shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

        print(f"generating {type_tissue_path}, video {number_video_path}")

        for idx, filename in enumerate(frame_files):
            img = cv2.imread(os.path.join(frames_dir, filename))
            video.write(img)

        video.release()

        print(f"saved on {output_video}")