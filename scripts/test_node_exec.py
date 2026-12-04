import sys, os, time
print("[STEP 1] Python started successfully!", flush=True)

try:
    import torch
    print(f"[STEP 2] PyTorch {torch.__version__} loaded!", flush=True)
    print(f"[STEP 3] CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"[STEP 4] Device: {torch.cuda.get_device_name(0)}", flush=True)
        x = torch.ones(100, 100, device="cuda")
        print(f"[STEP 5] GPU tensor test passed: sum = {x.sum().item()}", flush=True)
except Exception as e:
    print(f"[ERROR] Exception during torch check: {e}", flush=True)

print("[STEP 6] All test steps complete!", flush=True)
