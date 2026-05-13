#!/bin/bash
#SBATCH --job-name=features
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --mail-type=end,fail
#SBATCH --mail-user=kg8941@princeton.edu
#SBATCH --output=logs/step3_%a.out
#SBATCH --error=logs/step3_%a.err

STORIES=(piemanpni bronx forgot black)
STORY=${STORIES[$SLURM_ARRAY_TASK_ID]}

module purge
module load anaconda3/2025.6
conda activate neu480

echo "=== [$STORY] feature summary ==="
python feature_summary.py --story $STORY

echo "=== [$STORY] TR features ==="
python tr_features.py --story $STORY

echo "=== [$STORY] done ==="