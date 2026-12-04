#!/bin/bash
PROJECT_DIR="/cluster/VAST/civalab/users/rgnm9/multi task implementation"
CONFIG="$PROJECT_DIR/configs/flow/monuseg_flow_edgemap_geometric.yaml"
cd "$PROJECT_DIR"
source /home/rgnm9/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/VAST/civalab/users/rgnm9/newimp/sdenet-mmcv-loc
export PATH="/cluster/VAST/civalab/users/rgnm9/newimp/sdenet-mmcv-loc/bin:$PATH"
export HF_HOME="/cluster/VAST/civalab/users/rgnm9/newimp/sdenet-mmcv-loc/.cache/huggingface"
export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"
export PYTHONUNBUFFERED=1

echo "[Step 1] Testing simple python execution..."
python -u -c "print('[PyCheck] Python is running fine!', flush=True)"

echo "[Step 2] Testing torch import and CUDA..."
python -u scripts/test_cluster_node.py

echo "[Step 3] Done testing!"
