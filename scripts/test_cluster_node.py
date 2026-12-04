import sys, os, time
print("[test] 1. python running", flush=True)
import torch
print("[test] 2. torch version:", torch.__version__, flush=True)
print("[test] 3. cuda available:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    print("[test] 4. device count:", torch.cuda.device_count(), flush=True)
    t = torch.randn(10, 10, device="cuda")
    print("[test] 5. tensor allocated on cuda:", t.shape, flush=True)
print("[test] 6. all checks passed!", flush=True)
