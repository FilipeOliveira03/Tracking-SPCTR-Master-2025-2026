import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

path_small_gt = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/spctr_stenden_auto_annotations/small_specimen/1/ground_truth_validated.csv'
path_small_base = '/home/student/pythonproject_sem2/project_fixpoint/data/video/tracking_output/tapnextpp/small_specimen/1/tracking_small_specimen_1_predictions.csv'
path_small_fine = '/home/student/pythonproject_sem2/project_fixpoint/data/video/tracking_output/tapnextpp_3lay_vishead_48frames_lightrollaug/25/small_specimen/1/tracking_small_specimen_1_predictions.csv'


path_large_gt = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/spctr_stenden_auto_annotations/large_round_specimen/1/ground_truth_validated.csv'
path_large_base = '/home/student/pythonproject_sem2/project_fixpoint/data/video/tracking_output/tapnextpp/large_round_specimen/1/tracking_large_round_specimen_1_predictions.csv'
path_large_fine = '/home/student/pythonproject_sem2/project_fixpoint/data/video/tracking_output/tapnextpp_3lay_vishead_48frames_lightrollaug/25/large_round_specimen/1/tracking_large_round_specimen_1_predictions.csv'


def get_merged_distances(df_gt, df_base, df_fine, start_frame, end_frame):
    df_gt = df_gt[(df_gt['frame'] >= start_frame) & (df_gt['frame'] <= end_frame)]
    df_base = df_base[(df_base['frame'] >= start_frame) & (df_base['frame'] <= end_frame)]
    df_fine = df_fine[(df_fine['frame'] >= start_frame) & (df_fine['frame'] <= end_frame)]

    gt = df_gt[['frame', 'x', 'y']].rename(columns={'x': 'x_gt', 'y': 'y_gt'})
    base = df_base[['frame', 'x', 'y']].rename(columns={'x': 'x_base', 'y': 'y_base'})

    cols_fine = ['frame', 'x', 'y']
    if 'visibility' in df_fine.columns:
        cols_fine.append('visibility')
    fine = df_fine[cols_fine].rename(columns={'x': 'x_fine', 'y': 'y_fine'})

    merged = pd.merge(gt, base, on='frame', how='inner')
    merged = pd.merge(merged, fine, on='frame', how='inner')

    merged['dist_base'] = np.sqrt((merged['x_base'] - merged['x_gt']) ** 2 + (merged['y_base'] - merged['y_gt']) ** 2)
    merged['dist_fine'] = np.sqrt((merged['x_fine'] - merged['x_gt']) ** 2 + (merged['y_fine'] - merged['y_gt']) ** 2)

    return merged

def plot_small_specimen():
    print("A gerar Gráfico 1: Small Specimen (Clean Version)...")

    START_FRAME = 513
    END_FRAME = START_FRAME + 350

    df_gt = pd.read_csv(path_small_gt)
    df_base = pd.read_csv(path_small_base)
    df_fine = pd.read_csv(path_small_fine)

    merged = get_merged_distances(df_gt, df_base, df_fine, START_FRAME, END_FRAME)

    plt.figure(figsize=(8, 4))

    plt.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.6)

    plt.plot(merged['frame'], merged['dist_base'], label='Baseline Error', color='#1f77b4',
             linestyle='--', linewidth=1.5)

    plt.plot(merged['frame'], merged['dist_fine'], label='Fine-Tuned Error', color='#2ca02c',
             linestyle='-', linewidth=2.0)

    plt.xlabel('Frame Number', fontsize=14)
    plt.ylabel('Distance to GT (Pixels)', fontsize=14)

    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    plt.xlim(START_FRAME, END_FRAME)

    plt.grid(True, linestyle=':', alpha=0.5)

    plt.legend(fontsize=12, loc='upper left', frameon=False)

    plt.tight_layout()
    plt.show()


def plot_large_specimen():
    print("A gerar Gráfico 2: Large Specimen (Clean Version)...")

    START_FRAME = 1295
    END_FRAME = START_FRAME + 70

    df_gt = pd.read_csv(path_large_gt)
    df_base = pd.read_csv(path_large_base)
    df_fine = pd.read_csv(path_large_fine)

    merged = get_merged_distances(df_gt, df_base, df_fine, START_FRAME, END_FRAME)

    fig, ax = plt.subplots(figsize=(8, 4))

    if 'visibility' in merged.columns:
        occluded_frames = merged[merged['visibility'] == 1]['frame'].values
        for frame in occluded_frames:
            ax.axvspan(frame - 0.5, frame + 0.5, color='gray', alpha=0.2, lw=0)

    #ax.axvspan(-10, -9, color='gray', alpha=0.2, label='Severe Occlusion')

    ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.6)

    ax.plot(merged['frame'], merged['dist_base'], label='Baseline Error', color='#1f77b4',
            linestyle='--', linewidth=1.5)
    ax.plot(merged['frame'], merged['dist_fine'], label='Fine-Tuned Error', color='#2ca02c',
            linestyle='-', linewidth=2.0)

    ax.set_xlabel('Frame Number', fontsize=14)
    ax.set_ylabel('Distance to GT (Pixels)', fontsize=14)
    ax.tick_params(axis='both', which='major', labelsize=12)

    ax.set_xlim(START_FRAME, END_FRAME)

    ax.set_ylim(bottom=-2)

    ax.grid(True, linestyle=':', alpha=0.5)

    ax.legend(fontsize=12, loc='upper left', frameon=False)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_small_specimen()
    plot_large_specimen()