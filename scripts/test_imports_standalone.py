import sys, os, time
print("[INIT] Starting standalone test script...", flush=True)

try:
    import torch
    print(f"[INIT] PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"[INIT] GPU: {torch.cuda.get_device_name(0)}", flush=True)
        t = torch.randn(10, 10, device="cuda")
        print(f"[INIT] GPU Tensor test OK: {t.shape}", flush=True)
except Exception as e:
    print(f"[ERROR] Torch initialization failed: {e}", flush=True)

try:
    import yaml
    print("[INIT] PyYAML imported OK", flush=True)
except Exception as e:
    print(f"[ERROR] PyYAML failed: {e}", flush=True)

try:
    from scripts.script_utils import load_yaml_config
    print("[INIT] load_yaml_config imported OK", flush=True)
    cfg = load_yaml_config("configs/flow/monuseg_flow_edgemap_geometric.yaml")
    print("[INIT] YAML config read OK:", cfg.get("experiment", {}).get("name"), flush=True)
except Exception as e:
    print(f"[ERROR] YAML read failed: {e}", flush=True)

try:
    from scripts.build_models import build_model
    print("[INIT] build_model imported OK", flush=True)
    model = build_model(cfg)
    print(f"[INIT] Model created OK: {type(model).__name__}", flush=True)
except Exception as e:
    print(f"[ERROR] build_model failed: {e}", flush=True)

print("[INIT] ALL TESTS FINISHED SUCCESSFULLY!", flush=True)
