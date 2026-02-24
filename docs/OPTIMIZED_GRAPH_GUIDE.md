# Optimized Graph Pipeline - User Guide

This document provides instructions on how to run the GraphRAG experiment using the `OptimizedGraphBuilder`. This builder implements a 5-stage optimization pipeline including Naive Construction, SSEC Optimization, MrSE Partitioning, Structural Hole Detection, and Graph Repair.

## 1. Experiment Entry Point

The main entry point for running the experiment is `src/framework/main.py`.

### Command
To run the full optimized pipeline:

```bash
# Ensure you are in the correct conda environment (e.g., kgrag)
conda activate kgrag

# Navigate to the framework directory
cd src/framework

# Run the pipeline
# Note: Update LD_LIBRARY_PATH if necessary to avoid libstdc++ errors
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
python main.py -opt Option/merged_config.yaml -dataset_name <YOUR_DATASET_NAME> --method optimized_producer --force_rebuild
```

### Key Arguments
-   `-opt Option/merged_config.yaml`: Path to the configuration file.
-   `-dataset_name <NAME>`: Name of the dataset folder in `Data/` (e.g., `debug_ssec`, `hotpotqa_sample`).
-   `--method optimized_producer`: **CRITICAL**. This flag tells the factory to use the `OptimizedGraphBuilder` which contains the SSEC and KG_SEA logic.
-   `--force_rebuild`: Forces the graph to be rebuilt from scratch, ignoring cached checkpoints.
-   `--max_queries <N>`: Limits the number of queries to execute during evaluation (optional).

## 2. Configuration Settings

The primary configuration file is [merged_config.yaml](file:///home/jj/JJ2025/GraphRAG-Bench/src/framework/Option/merged_config.yaml).

### Optimized Graph Settings
Locate the `optimized_graph` section (or ensure these keys are present/overridden):

```yaml
graph:
  graph_type: "optimized_graph"
  enable_entity_description: true  # Must be TRUE for SSEC to validation
  
  # SSEC Settings
  ssec:
    enabled: true
    merge_threshold: 0.85
    
  # MrSE & Structural Hole Settings
  mrse:
    enabled: true
    
  # Repair Settings
  repair:
    enabled: true
```

*Note: The `optimized_producer` method automatically leverages specific presets, but `enable_entity_description` is crucial.*

## 3. Relevant Code Components

The following files contain the core logic for this pipeline:

### Core Logic
1.  **[OptimizedGraphBuilder.py](file:///home/jj/JJ2025/GraphRAG-Bench/src/framework/Core/Graph/OptimizedGraphBuilder.py)**
    -   **Role**: Orchestrator of the 5-stage pipeline.
    -   **Key Changes**: Now implements "Rich Extraction" in Stage 1 to capture `entity_description`.
    
2.  **[ssec_pipeline.py](file:///home/jj/JJ2025/GraphRAG-Bench/src/framework/src/core/ssec/ssec_pipeline.py)**
    -   **Role**: Handles Stage 2 (Semantic Structural Entity Consolidation).
    -   **Key Logic**: generated embeddings for node descriptions and merges semantically identical nodes.

3.  **[mrse_partitioner.py](file:///home/jj/JJ2025/GraphRAG-Bench/src/framework/src/core/e2m/mrse_partitioner.py)**
    -   **Role**: Handles Stage 3 (Multi-Relational Structural Entropy) for graph partitioning.

4.  **[structural_hole_detector.py](file:///home/jj/JJ2025/GraphRAG-Bench/src/framework/src/core/e2m/structural_hole_detector.py)**
    -   **Role**: Handles Stage 4 (Structural Hole Detection) to find missing links.

### Data Inputs
-   **Corpus**: `Data/<dataset_name>/Corpus.json` (Documents to process)
-   **Questions**: `Data/<dataset_name>/Question.json` (Q&A pairs for evaluation)

## 4. Intermediate Results

After running, check the `Data/<dataset_name>/` directory for:
-   `naive_intermediate.graphml`: The raw graph with descriptions.
-   `ssec_report.json`: Details of all node merges.
-   `repair_report.json`: Details of all edge repairs.
