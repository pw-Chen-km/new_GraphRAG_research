import torch
import sys
import os

print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
print(f"Is CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device count: {torch.cuda.device_count()}")
    print(f"Current device: {torch.cuda.current_device()}")
    print(f"Device name: {torch.cuda.get_device_name(0)}")
    
    # Try to allocate a small tensor
    try:
        x = torch.zeros((1000, 1000)).cuda()
        print("Successfully allocated 1M float32 tensor on GPU")
        
        # Try to allocate 12GB to simulate model loading
        print("Attempting to allocate 12GB to check OOM...")
        y = torch.zeros((12, 1024, 1024, 1024 // 4), dtype=torch.float32).cuda()
        print("Successfully allocated 12GB!")
    except Exception as e:
        print(f"Allocation failed: {e}")
else:
    print("CUDA not available")
    sys.exit(1)
