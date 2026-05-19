#!/bin/bash

echo "Model train_tapnextpp_2lay_noheads_48frames_lightrollaug..."
python -u /home/student/pythonproject_sem2/project_fixpoint/model/fine_tunning_tap_next/train_tapnextpp_2lay_noheads_48frames_lightrollaug.py > train_tapnextpp_2lay_noheads_48frames_lightrollaug.out 2>&1

echo "Model train_tapnextpp_2lay_vis_head_48frames_lightrollaug..."
python -u /home/student/pythonproject_sem2/project_fixpoint/model/fine_tunning_tap_next/train_tapnextpp_2lay_vis_head_48frames_lightrollaug.py > train_tapnextpp_2lay_vis_head_48frames_lightrollaug.out 2>&1

echo "Model train_tapnextpp_10lay_noheads_48frames_lightrollaug..."
python -u /home/student/pythonproject_sem2/project_fixpoint/model/fine_tunning_tap_next/train_tapnextpp_10lay_noheads_48frames_lightrollaug.py > train_tapnextpp_10lay_noheads_48frames_lightrollaug.out 2>&1


echo "All done"