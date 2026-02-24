#!/bin/bash

# Activate conda environment
source /home/jj/anaconda3/etc/profile.d/conda.sh
conda activate kgrag

# Export library path to fix potential mismatches
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

echo "========================================================"
echo "Starting Batch Naive Graph Construction"
echo "========================================================"

# Go to source directory
cd "$(dirname "$0")/../../src/graphrag" || exit 1

# Define datasets to process
DATASETS=("cs" "legal" "agriculture")

# Set environment variable to only build the naive graph
export ONLY_NAIVE_GRAPH=1

for dataset in "${DATASETS[@]}"; do
echo "--------------------------------------------------------"
echo ">> Running Optimized Graph Builder for [ UltraDomain/$dataset ]"
echo "--------------------------------------------------------"

# Run main.py with --build_only flag to stop after graph construction
CUDA_VISIBLE_DEVICES=0,1 python main.py \
    -opt Option/merged_config.yaml \
    -dataset_name "UltraDomain/$dataset" \
    --method optimized_producer \
    --force_rebuild \
    --build_only

echo "Done with UltraDomain/$dataset."
echo ""
done

echo "========================================================"
echo "Batch Naive Graph Construction Complete!"
echo "========================================================"
