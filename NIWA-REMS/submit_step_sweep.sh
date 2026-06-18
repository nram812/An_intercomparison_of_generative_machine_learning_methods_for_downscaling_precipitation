#!/bin/bash
#PBS -N niwarems_sweep
#PBS -l select=1:ncpus=4:mem=96gb:ngpus=1
#PBS -l walltime=06:00:00
#PBS -q a100q
#PBS -P niwa03712
#PBS -j oe
#PBS -o /esi/project/niwa00018/rampaln/PUBLICATIONS/2026/An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/NIWA-REMS/niwarems_sweep.log

cd /esi/project/niwa00018/rampaln/PUBLICATIONS/2026/An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/NIWA-REMS

/home/rampaln/.conda/envs/tf25/bin/python inference_step_sweep.py \
    --n_days 365 \
    --n_members 10 \
    --batch_size 64
