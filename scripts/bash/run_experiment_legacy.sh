#!/bin/bash

# Activate conda environment
source /home/jj/anaconda3/etc/profile.d/conda.sh
conda activate kgrag

# Export library path to fix potential mismatches
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

echo "========================================================"
echo "Starting Single-Run Dual Evaluation (Naive & Optimized)"
echo "========================================================"

# Go to source directory
cd src/framework

# Run Optimized Graph Experiment (which now includes Naive Evaluation)
echo ">> Running Optimized Graph Experiment on GPU 1..."
CUDA_VISIBLE_DEVICES=0,1 python main.py \
    -opt Option/merged_config.yaml \
    -dataset_name UltraDomain/legal \
    --method optimized_producer \
    --max_queries 10

# Run Manual Evaluation (to fix key errors)
echo ">> Running Manual Evaluation..."
python ../../manual_eval.py

echo "Experiment Complete!"
