def get_type_tumor_list() :
    return ['large_round_specimen', 'small_specimen']

def get_number_video_list() :
    return ['0', '1', '2', '3']



def get_weights_tapnext():
    return '/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/bootstapnext_ckpt.npz'

def get_weights_tapnextpp():
    return '/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/tapnextpp_ckpt.pt'

def get_finetunning_weights_tapnext_best(model : str):
    return f'/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/{model}/tapnextpp_BEST_MODEL.pth'

def get_finetunning_weights_tapnext(model : str, epoch: int, layers = 10):
    return f'/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/{model}/tapnextpp_{layers}_{epoch}epochs_ckpt.pth'

def get_finetunning_weights_filter_added_layer(model: str, epoch: int):
    return f'/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/{model}/tapnextpp_filter_layer_{epoch}epochs_ckpt.pth'

def get_finetunning_weights_filter_added_layer_best(model : str):
    return f'/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/{model}/tapnextpp_BEST_FILTER.pth'

def get_raw_frames_path(type_tumor_idx: int,video_idx: int):
    return f'/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/frames/{get_type_tumor_list()[type_tumor_idx]}/raw_video_frames/{get_number_video_list()[video_idx]}'

def get_predictions_video_path(model: str, type_tumor_idx: int,video_idx: int, epoch = None):
    if epoch is not None:
        return f'/home/student/pythonproject_sem2/project_fixpoint/data/video/tracking_output/{model}/{epoch}/{get_type_tumor_list()[type_tumor_idx]}/{get_number_video_list()[video_idx]}/tracking_{get_type_tumor_list()[type_tumor_idx]}_{get_number_video_list()[video_idx]}.mp4'
    return f'/home/student/pythonproject_sem2/project_fixpoint/data/video/tracking_output/{model}/{get_type_tumor_list()[type_tumor_idx]}/{get_number_video_list()[video_idx]}/tracking_{get_type_tumor_list()[type_tumor_idx]}_{get_number_video_list()[video_idx]}.mp4'


def get_predictions_csv_path(model: str, type_tumor_idx: int,video_idx: int, epoch = None):
    if epoch is not None:
        return f'/home/student/pythonproject_sem2/project_fixpoint/data/video/tracking_output/{model}/{epoch}/{get_type_tumor_list()[type_tumor_idx]}/{get_number_video_list()[video_idx]}/tracking_{get_type_tumor_list()[type_tumor_idx]}_{get_number_video_list()[video_idx]}_predictions.csv'
    return f'/home/student/pythonproject_sem2/project_fixpoint/data/video/tracking_output/{model}/{get_type_tumor_list()[type_tumor_idx]}/{get_number_video_list()[video_idx]}/tracking_{get_type_tumor_list()[type_tumor_idx]}_{get_number_video_list()[video_idx]}_predictions.csv'


def get_ground_truth_csv_path(type_tumor_idx: int,video_idx: int):
    return f'/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/spctr_stenden_auto_annotations/{get_type_tumor_list()[type_tumor_idx]}/{get_number_video_list()[video_idx]}/tracking_points.csv'


