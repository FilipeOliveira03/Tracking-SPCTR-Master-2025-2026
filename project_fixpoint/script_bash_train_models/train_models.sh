#!/bin/bash

echo "Model train_tapnextpp_10layers_48frames_lightaug..."
python -u /home/student/pythonproject_sem2/project_fixpoint/model/fine_tunning_tap_next/train_tapnextpp_10layers_48frames_lightaug.py > train_tapnextpp_10layers_48frames_lightaug.out 2>&1

echo "Model train_tapnextpp_10layers_48frames_rollaug..."
python -u /home/student/pythonproject_sem2/project_fixpoint/model/fine_tunning_tap_next/train_tapnextpp_10layers_48frames_rollaug.py > train_tapnextpp_10layers_48frames_rollaug.out 2>&1

echo "Model train_tapnextpp_10layers_48frames_lightrollaug..."
python -u /home/student/pythonproject_sem2/project_fixpoint/model/fine_tunning_tap_next/train_tapnextpp_10layers_48frames_lightrollaug.py > train_tapnextpp_10layers_48frames_lightrollaug.out 2>&1

echo "Model train_tapnextpp_adding_layer_48frames..."
python -u /home/student/pythonproject_sem2/project_fixpoint/model/fine_tunning_tap_next/train_tapnextpp_adding_layer_48frames.py > train_tapnextpp_adding_layer_48frames.out 2>&1

echo "Model train_tapnextpp_headsonly_48frames_lightrollaug..."
python -u /home/student/pythonproject_sem2/project_fixpoint/model/fine_tunning_tap_next/train_tapnextpp_headsonly_48frames_lightrollaug.py > train_tapnextpp_headsonly_48frames_lightrollaug.out 2>&1

echo "Model train_tapnextpp_2layers_48frames_lightrollaug..."
python -u /home/student/pythonproject_sem2/project_fixpoint/model/fine_tunning_tap_next/train_tapnextpp_2layers_48frames_lightrollaug.py > train_tapnextpp_2layers_48frames_lightrollaug.out 2>&1


echo "All done"