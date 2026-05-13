#!/bin/bash
#SBATCH --job-name=whistress
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:14:59
#SBATCH --mail-type=fail
#SBATCH --mail-user=kg8941@princeton.edu
#SBATCH --output=logs/step2_%a.out
#SBATCH --error=logs/step2_%a.err

STORIES=(piemanpni bronx forgot black)
STORY=${STORIES[$SLURM_ARRAY_TASK_ID]}

module purge
module load anaconda3/2025.6
conda activate neu480

export HF_HOME=/scratch/network/kg8941/hf_models
export HUGGINGFACE_HUB_CACHE=/scratch/network/kg8941/hf_models/hub
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

mkdir -p outputs/$STORY logs

echo "=== [$STORY] sentence stress ==="
python sentence_stress_annotation.py --story $STORY