#!/bin/bash

#SBATCH --job-name=multitask_glas_monusac_edgemap_geometric_masked_decoders_jreg_ce_512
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
CONFIG="/configs/multitask_glas_monusac/image_geometric_edgemap/multitask_glas_monusac_edgemap_geometric_masked_decoders_jreg_ce_512.yaml"
CHECKPOINT="/checkpoints/multitask_glas_monusac/multitask_glas_monusac_trimodal_masked_decoders_jreg_ce_binary_512px_sde_gray_k3/best.pt"

cd "" || exit 1

# Ensure log and output directories exist
mkdir -p "/slurm_logs"

# ==================================================
# Activate Conda Environment
# ==================================================

source /home/rgnm9/miniconda3/etc/profile.d/conda.sh

conda activate /cluster/VAST/civalab/users/rgnm9/newimp/sdenet-mmcv-loc
export PATH="/cluster/VAST/civalab/users/rgnm9/newimp/sdenet-mmcv-loc/bin:/usr/mvl2/rgnm9/.gemini/antigravity/bin:/usr/mvl2/rgnm9/.antigravity-ide-server/bin/2.7.0-71bedb45923debaf49871bdcb7c7d3a47918e247/bin/remote-cli:/usr/mvl2/rgnm9/.local/bin:/usr/mvl2/rgnm9/.local/bin:/usr/mvl2/rgnm9/.local/bin:/usr/mvl2/rgnm9/miniconda3/bin:/usr/mvl2/rgnm9/miniconda3/condabin:/usr/mvl2/rgnm9/.local/bin:/usr/mvl2/rgnm9/bin:/usr/share/Modules/bin:/usr/lib64/ccache:/usr/local/bin:/usr/bin:/usr/local/sbin:/usr/sbin:/opt/puppetlabs/bin"
export HF_HOME="/cluster/VAST/civalab/users/rgnm9/newimp/sdenet-mmcv-loc/.cache/huggingface"
export PYTHONPATH=":"
export PYTHONUNBUFFERED=1

# ==================================================
# Job Information
# ==================================================

echo "=========================================="
echo "SLURM JOB INFORMATION"
echo "=========================================="
echo "Job ID:       "
echo "Job Name:     "
echo "Node:         sandbox"
echo "Start Time:   Sun Nov 29 20:53:18 CST 2026"
echo "Project:      "
echo "Config:       "

echo ""
echo "=========================================="
echo "CONDA ENVIRONMENT"
echo "=========================================="
echo "Conda environment: base"
echo "Python executable: /usr/mvl2/rgnm9/miniconda3/bin/python"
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
# Step 1: Start Training (MULTITASK GLAS + MONUSAC MASKED DECODERS)
# ==================================================

echo ""
echo "=========================================="
echo "STARTING TRAINING: multitask_glas_monusac_edgemap_geometric_masked_decoders_jreg_ce_512"
echo "=========================================="

python -u scripts/train_multitask.py --config ""

TRAIN_EXIT_CODE=0

# ==================================================
# Step 2: Start Testing / Evaluation
# ==================================================

if [  -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "STARTING EVALUATION: multitask_glas_monusac_edgemap_geometric_masked_decoders_jreg_ce_512"
    echo "=========================================="

    if [ -f "" ]; then
        echo "Using checkpoint: "
        python -u scripts/test_multitask.py --config "" --checkpoint ""
    else
        echo "Checkpoint  not found. Running test with default config checkpoint..."
        python -u scripts/test_multitask.py --config ""
    fi

    EXIT_CODE=0
else
    echo ""
    echo "Training failed with exit code . Evaluation skipped."
    EXIT_CODE=
fi

# ==================================================
# Job Completion Summary
# ==================================================

echo ""
echo "=========================================="
echo "JOB FINISHED"
echo "=========================================="
echo "End Time:  Sun Nov 29 20:53:18 CST 2026"
echo "Exit Code: "

exit 
