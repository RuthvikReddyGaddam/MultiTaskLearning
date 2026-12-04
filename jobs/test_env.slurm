#!/bin/bash
#SBATCH --job-name=test_env
#SBATCH --output="/cluster/VAST/civalab/users/rgnm9/multi task implementation/slurm_logs/%x_%j.out"
#SBATCH --error="/cluster/VAST/civalab/users/rgnm9/multi task implementation/slurm_logs/%x_%j.err"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:V100:1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --account=pal-lab
#SBATCH --partition=pal-lab

source /home/rgnm9/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/VAST/civalab/users/rgnm9/newimp/sdenet-mmcv-loc
export PATH="/cluster/VAST/civalab/users/rgnm9/newimp/sdenet-mmcv-loc/bin:$PATH"
export PYTHONPATH="/cluster/VAST/civalab/users/rgnm9/multi task implementation:$PYTHONPATH"
export PYTHONUNBUFFERED=1

echo "Host: $(hostname)"
which python
python --version
python -u "/cluster/VAST/civalab/users/rgnm9/multi task implementation/scripts/test_imports_standalone.py"
