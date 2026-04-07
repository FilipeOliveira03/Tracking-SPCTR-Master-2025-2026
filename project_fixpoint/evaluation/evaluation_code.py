#MAE

import pandas as pd
import numpy as np

from paths.get_path import *

models = {
    'bootstapnext', 'tapnextpp'
}

model_name = models[0]

type_tumor_idx, video_idx = 1,2

predictions_path_csv = get_predictions_csv_path(model_name,type_tumor_idx, video_idx)
ground_truth_path_csv = get_ground_truth_csv_path(model_name,type_tumor_idx, video_idx)

def evaluate_tracking(predict_path, ground_truth_path, threshold_px=15):

    df_pred = pd.read_csv(predict_path)
    df_gt = pd.read_csv(ground_truth_path)

    df_eval = pd.merge(df_pred, df_gt, on='frame', suffixes=('_pred', '_gt'))

    # Euclidian distance
    # sqrt((x_gt - x_pred)^2 + (y_gt - y_pred)^2)
    df_eval['dist_error'] = np.sqrt(
        (df_eval['x_gt'] - df_eval['x_pred']) ** 2 +
        (df_eval['y_gt'] - df_eval['y_pred']) ** 2
    )

    #This shows that there are frames where the tracker moved a lot and was not accurate. if the tracker was always constant, then mae = rmse
    rmse = np.sqrt((df_eval['dist_error'] ** 2).mean())

    #Median error between all errors. if we measure the distance between real and pred, the distance is typically the value
    mae = df_eval['dist_error'].mean()

    #the value in the middle if we sort the error values. 50% of the frames have an error less than the result
    median_error = df_eval['dist_error'].median()

    # Is the percentage of frames where the error is smaller than the threshold
    pck = (df_eval['dist_error'] <= threshold_px).mean() * 100

    print(f"Erro Médio (MAE):    {mae:.2f} px")
    print(f"Erro RMSE:           {rmse:.2f} px")
    print(f"Erro Mediano:        {median_error:.2f} px")
    print(f"PCK threshold ({threshold_px}px):       {pck:.2f}%")

    return df_eval

evaluate_tracking(predictions_path_csv, ground_truth_path_csv)
