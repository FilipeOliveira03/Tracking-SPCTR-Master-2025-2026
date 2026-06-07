#!/bin/bash

echo "train_tapnextpp_adding_layer_48frames"
python -u /home/student/pythonproject_sem2/project_fixpoint/model/fine_tunning_tap_next/train_tapnextpp_adding_layer_48frames.py > train_tapnextpp_adding_layer_48frames.out 2>&1

echo "All done"