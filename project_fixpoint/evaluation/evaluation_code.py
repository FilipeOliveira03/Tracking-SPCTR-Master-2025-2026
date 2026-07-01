import pandas as pd
import numpy as np

from paths.get_path import *

epochs = [25,50,75,100]

thresholds_large = [8, 16, 32]
thresholds_small = [12, 24, 48]

for epk in epochs:
    for i in range(2):
        epoch = epk

        models = [
            'bootstapnext',
            'tapnextpp',
            f'tapnextpp_fine_tunned_10layers_48frames',
            f'tapnextpp_fine_tunned_10layers_32frames',
            f'tapnextpp_headsonly_48frames',
            f'tapnextpp_headsonly_48frames_lightrollaug',
            'tapnextpp_10layers_48frames_lightrollaug',
            'tapnextpp_2layers_48frames_lightrollaug',
            'tapnextpp_2layers_48frames_lightaug',
            'tapnextpp_2layers_48frames_rollaug',
            'tapnextpp_adding_layer',#48 frames lightrollaug
            'tapnextpp_visible_head_only',
            'tapnextpp_2lay_vishead_48frames_lightrollaug',
            'tapnextpp_2lay_noheads_48frames_lightrollaug',
            'tapnextpp_3lay_vishead_48frames_lightrollaug',
            'tapnextpp_10lay_vishead_48frames_lightrollaug',
            'tapnextpp_4lay_vishead_48frames_lightrollaug',
            'tapnextpp_5lay_vishead_48frames_lightrollaug',
            'train_tapnextpp_3lay_vis_head_48frames_lightrollaug',
        ]

        model_name = models[14]

        type_tumor_idx, video_idx = i, 1


        predictions_path_csv = get_predictions_csv_path(model_name, type_tumor_idx, video_idx, epoch)

        ground_truth_path_csv = get_ground_truth_csv_path(type_tumor_idx, video_idx)


        def evaluate_tracking(predict_path, ground_truth_path, thresholds_px=[11, 22, 44]):

            df_pred = pd.read_csv(predict_path)
            df_gt = pd.read_csv(ground_truth_path)

            df_eval = pd.merge(df_pred, df_gt, on='frame', how='left', suffixes=('_pred', '_gt'))

            df_eval['visibility_gt'] = df_eval['visibility_gt'].fillna(1)


            df_eval['dist_error'] = np.sqrt(
                (df_eval['x_gt'] - df_eval['x_pred']) ** 2 +
                (df_eval['y_gt'] - df_eval['y_pred']) ** 2
            )

            visible_mask_gt = df_eval['visibility_gt'] == 2
            visible_points = df_eval[visible_mask_gt]

            oa = (df_eval['visibility_pred'] == df_eval['visibility_gt']).mean() * 100

            pos_acc_list = []
            jaccard_list = []

            for th in thresholds_px:
                within_th = (visible_points['dist_error'] <= th).sum()
                pos_acc = within_th / len(visible_points) if len(visible_points) > 0 else 0
                pos_acc_list.append(pos_acc)


                TP = ((df_eval['visibility_gt'] == 2) & (df_eval['visibility_pred'] == 2) & (df_eval['dist_error'] <= th)).sum()

                FP = ((df_eval['visibility_gt'] == 1) & (df_eval['visibility_pred'] == 2)).sum() + \
                     ((df_eval['visibility_gt'] == 2) & (df_eval['visibility_pred'] == 2) & (df_eval['dist_error'] > th)).sum()

                FN = ((df_eval['visibility_gt'] == 2) & (df_eval['visibility_pred'] == 1)).sum()

                jaccard = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0
                jaccard_list.append(jaccard)

            avg_pos_acc = np.mean(pos_acc_list) * 100
            aj = np.mean(jaccard_list) * 100

            print(f"{model_name}")
            print(f"{get_type_tumor_list()[type_tumor_idx]}")
            print(f"{get_number_video_list()[video_idx]}")
            print(f"{epoch} epoch")
            print(f"Occlusion Accuracy (OA): {oa:.2f}%")
            print(f"Position Accuracy (\u03B4avg): {avg_pos_acc:.2f}% (Thresholds: {thresholds_px})")
            print(f"Average Jaccard (AJ): {aj:.2f}%")

            return df_eval


        if i == 0:
            evaluate_tracking(predictions_path_csv, ground_truth_path_csv, thresholds_small)
        elif i == 1:
            evaluate_tracking(predictions_path_csv, ground_truth_path_csv, thresholds_large)
