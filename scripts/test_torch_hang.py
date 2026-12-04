import sys, time
print("[HANG_TEST] Step 1: Python started", flush=True)
t0 = time.time()
print("[HANG_TEST] Step 2: About to import torch...", flush=True)
import torch
print(f"[HANG_TEST] Step 3: Torch imported in {time.time() - t0:.2f}s! PyTorch version: {torch.__version__}", flush=True)

t1 = time.time()
print("[HANG_TEST] Step 4: Calling torch.cuda.is_available()...", flush=True)
avail = torch.cuda.is_available()
print(f"[HANG_TEST] Step 5: cuda.is_available() returned {avail} in {time.time() - t1:.2f}s", flush=True)
