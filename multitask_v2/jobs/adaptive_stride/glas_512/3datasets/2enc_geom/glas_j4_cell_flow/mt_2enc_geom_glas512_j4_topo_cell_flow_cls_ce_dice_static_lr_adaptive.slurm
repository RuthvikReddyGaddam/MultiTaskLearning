#!/bin/bash

#SBATCH --job-name=mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive
#SBATCH --output="/cluster/VAST/civalab/users/rgnm9/multi task implementation/multitask_v2/slurm_logs/%x_%j.out"
#SBATCH --error="/cluster/VAST/civalab/users/rgnm9/multi task implementation/multitask_v2/slurm_logs/%x_%j.err"

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:V100:1
#SBATCH --mem=64G
#SBATCH --time=32:00:00
#SBATCH --account=pal-lab
#SBATCH --partition=pal-lab

PROJECT_DIR="/cluster/VAST/civalab/users/rgnm9/multi task implementation/multitask_v2"
CONFIG="$PROJECT_DIR/configs/adaptive_stride/glas_512/3datasets/2enc_geom/glas_j4_cell_flow/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive.yaml"
CHECKPOINT="$PROJECT_DIR/checkpoints/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/best.pt"

cd "$PROJECT_DIR" || { echo "ERROR: Failed to cd to $PROJECT_DIR" >&2; exit 1; }
mkdir -p "$PROJECT_DIR/slurm_logs"

if [ ! -f "$CONFIG" ]; then
    echo "ERROR: Config file not found: $CONFIG" >&2
    exit 1
fi

for CONDA_SH in \
    "/home/rgnm9/miniconda3/etc/profile.d/conda.sh" \
    "$HOME/miniconda3/etc/profile.d/conda.sh" \
    "/usr/mvl2/rgnm9/miniconda3/etc/profile.d/conda.sh"; do
    if [ -f "$CONDA_SH" ]; then
        source "$CONDA_SH"
        break
    fi
done

TARGET_ENV="/cluster/VAST/civalab/users/rgnm9/newimp/sdenet-mmcv-loc"
if [ -d "$TARGET_ENV" ]; then
    conda activate "$TARGET_ENV" 2>/dev/null || true
    export PATH="$TARGET_ENV/bin:$PATH"
    export HF_HOME="$TARGET_ENV/.cache/huggingface"
elif [ -d "/usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru" ]; then
    conda activate sdenet-meru 2>/dev/null || true
    export PATH="/usr/mvl2/rgnm9/miniconda3/envs/sdenet-meru/bin:$PATH"
fi
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo "=========================================="
echo "SLURM JOB: $SLURM_JOB_NAME (ID: $SLURM_JOB_ID)"
echo "Node: $(hostname) | Start: $(date)"
echo "Project: $PROJECT_DIR"
echo "Config:  $CONFIG"
echo "Python:  $(which python) ($(python --version 2>&1))"
echo "=========================================="
nvidia-smi || { echo "ERROR: nvidia-smi failed on $(hostname)" >&2; exit 1; }
python -u -c "import torch; assert torch.cuda.is_available(), 'CUDA is not available in PyTorch'; print('PyTorch:', torch.__version__, '| GPU:', torch.cuda.get_device_name(0))" || exit 1

echo "Launching single-node single-GPU training..."
python -u scripts/train_multitask.py --config "$CONFIG"
TRAIN_EXIT_CODE=$?

if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    if [ -f "$CHECKPOINT" ]; then
        python -u scripts/test_multitask.py --config "$CONFIG" --checkpoint "$CHECKPOINT"
    else
        python -u scripts/test_multitask.py --config "$CONFIG"
    fi
    EXIT_CODE=$?
else
    echo "Training failed with exit code $TRAIN_EXIT_CODE. Evaluation skipped."
    EXIT_CODE=$TRAIN_EXIT_CODE
fi

echo "Job finished at $(date) with exit code $EXIT_CODE"
exit $EXIT_CODE
