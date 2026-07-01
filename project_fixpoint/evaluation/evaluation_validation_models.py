import pandas as pd
import numpy as np
import os
import re
from paths.get_path import *

epochs = [25, 50, 75, 100]

models = [
    # 'bootstapnext',
    # 'tapnextpp',
    'tapnextpp_fine_tunned_10layers_48frames',
    'tapnextpp_fine_tunned_10layers_32frames',
    'tapnextpp_headsonly_48frames',
    'tapnextpp_headsonly_48frames_lightrollaug',
    'tapnextpp_10layers_48frames_lightrollaug',
    'tapnextpp_2layers_48frames_lightrollaug',
    'tapnextpp_2layers_48frames_lightaug',
    'tapnextpp_2layers_48frames_rollaug',
    'tapnextpp_adding_layer',
    'tapnextpp_visible_head_only',
    'tapnextpp_2lay_vishead_48frames_lightrollaug',
    'tapnextpp_2lay_noheads_48frames_lightrollaug',
    'tapnextpp_3lay_vishead_48frames_lightrollaug',
    'tapnextpp_10lay_vishead_48frames_lightrollaug',
    'tapnextpp_4lay_vishead_48frames_lightrollaug',
    'tapnextpp_5lay_vishead_48frames_lightrollaug',
]


def get_predictions_csv_val_path(model: str, epoch: str):
    folder = f'/home/student/pythonproject_sem2/project_fixpoint/data/video/tracking_output/{model}/validation/'

    numeros = re.findall(r'\d+', epoch)
    if not numeros:
        raise ValueError(f"Não foi encontrado nenhum número na string epoch: '{epoch}'")

    epoch_num = numeros[0]

    if not os.path.exists(folder):
        return None

    for item in os.listdir(folder):
        if epoch_num in item:
            return os.path.join(folder, item, 'predictions.csv')

    return None


def evaluate_tracking(predict_path, ground_truth_path, thresholds_px=[8, 16, 32]):
    if not predict_path or not os.path.exists(predict_path) or not os.path.exists(ground_truth_path):
        return None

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

    return {'OA': oa, 'Pos_Acc': avg_pos_acc, 'AJ': aj}


all_results = []

type_tumor_idx = 1
video_idx = 0

for model_name in models:
    for epoch in epochs:
        predictions_path_csv = get_predictions_csv_val_path(model_name, str(epoch))
        ground_truth_path_csv = get_annotaions_validation_csv_path(type_tumor_idx, video_idx)

        metrics = evaluate_tracking(predictions_path_csv, ground_truth_path_csv)

        if metrics:
            all_results.append({
                'Modelo': model_name,
                'Época': epoch,
                'Pos_Acc (%)': metrics['Pos_Acc'],
                'OA (%)': metrics['OA'],  # Guardamos as outras para saberes o que esperar, mas não ditam o ranking
                'AJ (%)': metrics['AJ']
            })

df_results = pd.DataFrame(all_results)

if not df_results.empty:

    # --- RANKING ÚNICO: POSITION ACCURACY (Sem duplicados) ---
    # Encontra o índice da melhor época para cada modelo focado 100% na Position Accuracy
    idx_best_pos = df_results.groupby('Modelo')['Pos_Acc (%)'].idxmax()
    df_pos_unique = df_results.loc[idx_best_pos]

    # Ordena o dataframe final do melhor para o pior modelo com base na Posição
    df_pos_unique = df_pos_unique.sort_values(by=['Pos_Acc (%)'], ascending=[False]).reset_index(drop=True)

    best_pos = df_pos_unique.iloc[0]

    print("=" * 90)
    print("🏆 VENCEDOR ABSOLUTO - FOCO EM POSITION ACCURACY (\u03B4avg)")
    print("=" * 90)
    print(f"O Modelo Escolhido é: {best_pos['Modelo']} (Época: {best_pos['Época']})")
    print(f"Precisão de Posição: {best_pos['Pos_Acc (%)']:.2f}%")
    print(f"(Nota: Oclusões registadas a {best_pos['OA (%)']:.2f}% | AJ a {best_pos['AJ (%)']:.2f}%)\n")

    print("-" * 90)
    print("RANKING COMPLETO DE MODELOS (Ordenado por Position Accuracy):")
    print("-" * 90)
    print(df_pos_unique[['Modelo', 'Época', 'Pos_Acc (%)', 'OA (%)', 'AJ (%)']].to_string(index=False))
    print("\n")

else:
    print("Nenhum resultado encontrado. Verifica se os CSVs de validação já foram gerados.")