from datasets import load_dataset

try:
    print("Loading UltraDomain dataset...")
    # Load stream to be fast
    dataset = load_dataset("TommyChien/UltraDomain", split="train", streaming=True)
    
    print("Inspecting first 20 examples for domain info...")
    for i, example in enumerate(dataset):
        if i >= 20: break
        print(f"--- Example {i} ---")
        print(f"Meta: {example.get('meta')}")
        print(f"Label: {example.get('label')}")
        # print(f"Input snippet: {example.get('input')[:50]}...")

except Exception as e:
    print(f"Error: {e}")
