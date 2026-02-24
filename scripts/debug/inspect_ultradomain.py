from datasets import load_dataset
import pandas as pd

try:
    print("Loading UltraDomain dataset...")
    # Load the dataset
    dataset = load_dataset("TommyChien/UltraDomain", split="train", streaming=True)
    
    print("Fetching first example...")
    # Get the first example
    example = next(iter(dataset))
    
    print("\nKeys:", example.keys())
    print("\nValue Types:")
    for key, value in example.items():
        print(f"{key}: {type(value)}")
        
    print("\nFirst Example Content:")
    print(pd.DataFrame([example]).to_markdown())

except Exception as e:
    print(f"Error: {e}")
