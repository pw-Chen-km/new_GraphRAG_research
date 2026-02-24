#!/bin/bash

# Activate conda environment
source /home/jj/anaconda3/etc/profile.d/conda.sh
conda activate kgrag

# Export library path to fix potential mismatches
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

echo "========================================================"
echo "Starting Single Naive Graph Construction (Debug)"
echo "========================================================"

# Go to source directory
cd "$(dirname "$0")/../../src/graphrag" || exit 1

# Set environment variable to only build the naive graph
export ONLY_NAIVE_GRAPH=1

# Process ONLY a very small number of chunks to prevent hanging and see errors quickly
export MAX_CHUNKS=10 

echo "--------------------------------------------------------"
echo ">> Running Optimized Graph Builder for [ UltraDomain/cs ]"
echo ">> Limit: $MAX_CHUNKS chunks"
echo "--------------------------------------------------------"

# Run main.py with --build_only flag to stop after graph construction
CUDA_VISIBLE_DEVICES=0,1 python main.py \
    -opt Option/merged_config.yaml \
    -dataset_name "UltraDomain/cs" \
    --method optimized_producer \
    --force_rebuild \
    --build_only

echo "Done."
echo "========================================================"
echo "Single Naive Graph Construction Complete!"
echo "========================================================"
