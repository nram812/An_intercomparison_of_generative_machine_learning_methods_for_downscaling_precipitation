#!/bin/bash
#PBS -N gcm_inference
#PBS -l walltime=05:59:30
#PBS -A niwa03712
#PBS -q a100q
#PBS -l select=1:ncpus=10:ngpus=1:mem=120GB:nodepool=a100p
#PBS -koed

LOG_DIR="/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/DeltaDDPM/generate_predictions/logs"
mkdir -p "$LOG_DIR"
exec > "${LOG_DIR}/gcm_inference_output.log" 2> "${LOG_DIR}/gcm_inference_error.log"

echo "Running on node: $(hostname)"
echo "Job started: $(date)"
nvidia-smi

. /opt/niwa/profile/spack_v0.23_2025.05.1.sh
export LD_LIBRARY_PATH=/home/rampaln/.conda/envs/tf25/lib:$LD_LIBRARY_PATH
export CUDA_HOME=/home/rampaln/.conda/envs/tf25
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export PATH=$CUDA_HOME/bin:$PATH

/home/rampaln/.conda/envs/tf25/bin/python \
    "/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/DeltaDDPM/generate_predictions/inference_multi_gcm_fewstep.py" \
    --n_members 5 \
    --n_steps 25 \
    --batch_size 64 \
    --output_dir "/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/gcm_inference_outputs/DeltaDDPM"

echo "Job finished: $(date)"