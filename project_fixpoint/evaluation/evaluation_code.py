import pandas as pd
import numpy as np

from paths.get_path import *

epoch = 15


models = [
    'bootstapnext',
    'tapnextpp',
    f'bootstapnext_fine_tunned_{epoch}',
    f'tapnextpp_fine_tunned_10layers_48frames',
]

model_name = models[3]

type_tumor_idx, video_idx = 0, 1

predictions_path_csv = get_predictions_csv_path(model_name, type_tumor_idx, video_idx, epoch)
ground_truth_path_csv = get_ground_truth_csv_path(type_tumor_idx, video_idx)


def evaluate_tracking(predict_path, ground_truth_path, thresholds_px=[16]):

    df_pred = pd.read_csv(predict_path)
    df_gt = pd.read_csv(ground_truth_path)

    # 1. Fazemos um left join para manter TODOS os frames que existem nas predições
    df_eval = pd.merge(df_pred, df_gt, on='frame', how='left', suffixes=('_pred', '_gt'))

    # 2. Para os frames que não existiam na GT, a visibilidade será NaN.
    # Preenchemos com 1 (assumindo que 1 é o valor para "ocluído" com base no código abaixo)
    df_eval['visibility_gt'] = df_eval['visibility_gt'].fillna(1)

    # O dist_error será NaN para os frames ocluídos em falta na GT, o que é perfeitamente
    # aceitável pois não é usado para avaliar frames ocluídos.
    df_eval['dist_error'] = np.sqrt(
        (df_eval['x_gt'] - df_eval['x_pred']) ** 2 +
        (df_eval['y_gt'] - df_eval['y_pred']) ** 2
    )

    # A máscara agora verifica o valor 2 (Visible)
    visible_mask_gt = df_eval['visibility_gt'] == 2
    visible_points = df_eval[visible_mask_gt]

    # Occlusion Accuracy: compara se ambas as colunas têm o mesmo valor de visibilidade
    oa = (df_eval['visibility_pred'] == df_eval['visibility_gt']).mean() * 100

    pos_acc_list = []
    jaccard_list = []

    for th in thresholds_px:
        within_th = (visible_points['dist_error'] <= th).sum()
        pos_acc = within_th / len(visible_points) if len(visible_points) > 0 else 0
        pos_acc_list.append(pos_acc)

        # TP: GT é 2 (visível), Predição é 2 (visível) e o erro está dentro do limite
        TP = ((df_eval['visibility_gt'] == 2) & (df_eval['visibility_pred'] == 2) & (df_eval['dist_error'] <= th)).sum()

        # FP: GT é 1 (ocluído) mas Predição é 2 (visível) OU
        # Ambos são 2 (visível) mas o erro espacial ultrapassa o limite
        FP = ((df_eval['visibility_gt'] == 1) & (df_eval['visibility_pred'] == 2)).sum() + \
             ((df_eval['visibility_gt'] == 2) & (df_eval['visibility_pred'] == 2) & (df_eval['dist_error'] > th)).sum()

        # FN: GT é 2 (visível) mas a Predição é 1 (ocluído)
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


evaluate_tracking(predictions_path_csv, ground_truth_path_csv)