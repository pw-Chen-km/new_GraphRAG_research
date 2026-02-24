import sys
import os
import pandas as pd
import asyncio
from pathlib import Path

# Add project root to path
sys.path.insert(0, "/home/jj/JJ2025/GraphRAG-Bench/src/framework")

from Core.Utils.Evaluation import Evaluator
from Core.Utils.Display import MetricsDisplay

async def run_manual_eval(file_path, dataset_name, label):
    print(f"\n==============================================")
    print(f"Running Manual Evaluation for: {label}")
    print(f"File: {file_path}")
    print(f"==============================================")
    
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        return

    # Load DF and fix column name
    df = pd.read_json(file_path, lines=True)
    if 'Answer' in df.columns:
        print("Fixing 'Answer' column case...")
        df.rename(columns={'Answer': 'answer'}, inplace=True)
        # Save temporary fixed file
        temp_path = file_path + ".fixed.json"
        df.to_json(temp_path, orient='records', lines=True)
        eval_path = temp_path
    else:
        eval_path = file_path
        
    try:
        evaluator = Evaluator(eval_path, dataset_name)
        # Force mode to short-form if needed, or let it detect
        # dataset_name 'default' might map to 'short-form' by default or fail?
        # DatasetModeMapper maps unknown to "short-form".
        
        results = await evaluator.evaluate()
        MetricsDisplay.show_performance_metrics(results)
        
        # Save metrics
        metrics_path = os.path.dirname(file_path) + "/manual_metrics.json"
        import json
        with open(metrics_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Metrics saved to {metrics_path}")
        
    except Exception as e:
        print(f"Evaluation failed: {e}")
        import traceback
        traceback.print_exc()

async def main():
    # Target dataset: UltraDomain/legal
    base_dir = "/home/jj/JJ2025/GraphRAG-Bench/src/framework/Data/UltraDomain/legal/default/Results"
    naive_path = f"{base_dir}/naive_baseline/results.json"
    opt_path = f"{base_dir}/results.json"
    
    await run_manual_eval(naive_path, "UltraDomain/legal", "Naive Baseline")
    await run_manual_eval(opt_path, "UltraDomain/legal", "Optimized Graph")

if __name__ == "__main__":
    asyncio.run(main())
