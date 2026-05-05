from paths.get_path import *


def video_initial_information(type_tumor_idx=0, video_idx=2):
    type_tumor_list = get_type_tumor_list()

    number_video_list = get_number_video_list()

    video_dict = {
        f'{type_tumor_list[0]}_{number_video_list[2]}': {  # large_round_specimen
            'initial_frame': 67,
            'initial_point_y': 676,
            'initial_point_x': 2047,
        },
        f'{type_tumor_list[1]}_{number_video_list[2]}': {  # small_specimen
            'initial_frame': 9,
            'initial_point_y': 160,
            'initial_point_x': 1996,
        },
    }

    INITIAL_FRAME = video_dict[f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}'][
        'initial_frame']
    initial_point_y = video_dict[f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}'][
        'initial_point_y']
    initial_point_x = video_dict[f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}'][
        'initial_point_x']

    return INITIAL_FRAME, initial_point_y, initial_point_x

