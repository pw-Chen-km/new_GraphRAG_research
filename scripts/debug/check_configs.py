from datasets import get_dataset_config_names

try:
    configs = get_dataset_config_names("TommyChien/UltraDomain")
    print("Available configurations:", configs)
except Exception as e:
    print(f"Error fetching configs: {e}")
