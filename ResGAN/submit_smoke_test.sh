#!/bin/bash
#PBS -N smoke_test_gan
#PBS -l walltime=00:30:00
#PBS -A niwa03712
#PBS -q a100q
#PBS -l select=1:ncpus=10:ngpus=1:mem=250GB:nodepool=a100p
#PBS -koed

LOG_DIR="/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/ResGAN/logs"
mkdir -p "$LOG_DIR"
exec > "${LOG_DIR}/smoke_test_output.log" 2> "${LOG_DIR}/smoke_test_error.log"

echo "Running on node: $(hostname)"
echo "Job started: $(date)"
nvidia-smi

. /opt/niwa/profile/spack_v0.23_2025.05.1.sh
export LD_LIBRARY_PATH=/home/rampaln/.conda/envs/tf25/lib:$LD_LIBRARY_PATH
export CUDA_HOME=/home/rampaln/.conda/envs/tf25
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export PATH=$CUDA_HOME/bin:$PATH

echo ""
echo "========== ResGAN Smoke Test =========="
/home/rampaln/.conda/envs/tf25/bin/python \
    "/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/ResGAN/smoke_test.py"
RESGAN_EXIT=$?

echo ""
echo "========== ResGAN_v2 Smoke Test =========="
/home/rampaln/.conda/envs/tf25/bin/python \
    "/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/ResGAN_v2/smoke_test.py"
RESGANV2_EXIT=$?

echo ""
echo "========== Results =========="
echo "ResGAN:    exit code $RESGAN_EXIT"
echo "ResGAN_v2: exit code $RESGANV2_EXIT"
echo "Job finished: $(date)"
