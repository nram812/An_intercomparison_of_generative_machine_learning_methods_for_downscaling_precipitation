#!/bin/bash
#PBS -N analysis_figs
#PBS -l walltime=04:00:00
#PBS -A niwa03712
#PBS -q a100q
#PBS -l select=1:ncpus=10:ngpus=0:mem=60GB:nodepool=a100p
#PBS -koed

LOG_DIR="/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/DeltaDDPM/generate_predictions/logs"
mkdir -p "$LOG_DIR"
exec > "${LOG_DIR}/analysis_figs_output.log" 2> "${LOG_DIR}/analysis_figs_error.log"

echo "Running on node: $(hostname)"
echo "Job started: $(date)"

. /opt/niwa/profile/spack_v0.23_2025.05.1.sh
export LD_LIBRARY_PATH=/home/rampaln/.conda/envs/tf25/lib:$LD_LIBRARY_PATH
export CUDA_HOME=/home/rampaln/.conda/envs/tf25
export PATH=$CUDA_HOME/bin:$PATH

RESULTS_DIR="/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/models/gcm_inference_results"

/home/rampaln/.conda/envs/tf25/bin/python \
    "/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/DeltaDDPM/generate_predictions/analysis_figures.py" \
    --input_dir "$RESULTS_DIR" \
    --training_gcm "ACCESS-CM2" \
    --dpi 300

echo "Job finished: $(date)"