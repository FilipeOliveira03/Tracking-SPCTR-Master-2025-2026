#!/bin/bash

echo "Model train_tapnextpp_2layers_48frames_lightaug..."
python -u /home/student/pythonproject_sem2/project_fixpoint/model/fine_tunning_tap_next/train_tapnextpp_2layers_48frames_lightaug.py > train_tapnextpp_2layers_48frames_lightaug.out 2>&1

echo "Model train_tapnextpp_2layers_48frames_rollaug..."
python -u /home/student/pythonproject_sem2/project_fixpoint/model/fine_tunning_tap_next/train_tapnextpp_2layers_48frames_rollaug.py > train_tapnextpp_2layers_48frames_rollaug.out 2>&1

echo "All done"