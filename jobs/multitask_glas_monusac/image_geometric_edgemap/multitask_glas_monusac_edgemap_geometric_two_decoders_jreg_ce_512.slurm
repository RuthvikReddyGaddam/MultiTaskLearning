#!/bin/bash

#SBATCH --job-name=multitask_glas_monusac_edgemap_geometric_two_decoders_jreg_ce_512
#SBATCH --output="/cluster/VAST/civalab/users/rgnm9/multi task implementation/slurm_logs/%x_%j.out"
#SBATCH --error="/cluster/VAST/civalab/users/rgnm9/multi task implementation/slurm_logs/%x_%j.err"

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:V100:1
#SBATCH --mem=32G
#SBATCH --time=32:00:00
#SBATCH --account=pal-lab
#SBATCH --partition=pal-lab

# ==================================================
# Project & Configuration
# ==================================================

PROJECT_DIR="/cluster/VAST/civalab/users/rgnm9/multi task implementation"
CONFIG="$PROJECT_DIR/configs/multitask_glas_monusac/image_geometric_edgemap/multitask_glas_monusac_edgemap_geometric_two_decoders_jreg_ce_512.yaml"
CHECKPOINT="$PROJECT_DIR/checkpoints/multitask_glas_monusac/multitask_glas_monusac_trimodal_two_decoders_jreg_ce_binary_512px_sde_gray_k3/best.pt"

cd "$PROJECT_DIR" || exit 1

# Ensure log and output directories exist
mkdir -p "$PROJECT_DIR/slurm_logs"

# ==================================================
# Activate Conda Environment
# ==================================================

source /home/rgnm9/miniconda3/etc/profile.d/conda.sh

conda activate /cluster/VAST/civalab/users/rgnm9/newimp/sdenet-mmcv-loc
export PATH="/cluster/VAST/civalab/users/rgnm9/newimp/sdenet-mmcv-loc/bin:$PATH"
export HF_HOME="/cluster/VAST/civalab/users/rgnm9/newimp/sdenet-mmcv-loc/.cache/huggingface"
export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"
export PYTHONUNBUFFERED=1

# ==================================================
# Job Information
# ==================================================

echo "=========================================="
echo "SLURM JOB INFORMATION"
echo "=========================================="
echo "Job ID:       $SLURM_JOB_ID"
echo "Job Name:     $SLURM_JOB_NAME"
echo "Node:         $(hostname)"
echo "Start Time:   $(date)"
echo "Project:      $PROJECT_DIR"
echo "Config:       $CONFIG"

echo ""
echo "=========================================="
echo "CONDA ENVIRONMENT"
echo "=========================================="
echo "Conda environment: $CONDA_DEFAULT_ENV"
echo "Python executable: $(which python)"
echo "Python version:"
python --version

# ==================================================
# GPU Information
# ==================================================

echo ""
echo "=========================================="
echo "GPU INFORMATION"
echo "=========================================="
nvidia-smi

# ==================================================
# Step 1: Start Training (GLAS + MONUSAC TWO DECODERS JREG CE)
# ==================================================

echo ""
echo "=========================================="
echo "STARTING TRAINING: multitask_glas_monusac_edgemap_geometric_two_decoders_jreg_ce_512"
echo "=========================================="

python -u scripts/train_multitask.py --config "$CONFIG"

TRAIN_EXIT_CODE=$?

# ==================================================
# Step 2: Start Testing / Evaluation
# ==================================================

if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "STARTING EVALUATION: multitask_glas_monusac_edgemap_geometric_two_decoders_jreg_ce_512"
    echo "=========================================="

    if [ -f "$CHECKPOINT" ]; then
        echo "Using checkpoint: $CHECKPOINT"
        python -u scripts/test_multitask.py --config "$CONFIG" --checkpoint "$CHECKPOINT"
    else
        echo "Checkpoint $CHECKPOINT not found. Running test with default config checkpoint..."
        python -u scripts/test_multitask.py --config "$CONFIG"
    fi

    EXIT_CODE=$?
else
    echo ""
    echo "Training failed with exit code $TRAIN_EXIT_CODE. Evaluation skipped."
    EXIT_CODE=$TRAIN_EXIT_CODE
fi

# ==================================================
# Job Completion Summary
# ==================================================

echo ""
echo "=========================================="
echo "JOB FINISHED"
echo "=========================================="
echo "End Time:  $(date)"
echo "Exit Code: $EXIT_CODE"

exit $EXIT_CODE
