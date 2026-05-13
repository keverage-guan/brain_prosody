#!/bin/bash
#SBATCH --job-name=prep
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --mail-type=fail
#SBATCH --mail-user=kg8941@princeton.edu
#SBATCH --output=logs/step1_%a.out
#SBATCH --error=logs/step1_%a.err

STORIES=(piemanpni bronx forgot black)
STORY=${STORIES[$SLURM_ARRAY_TASK_ID]}

module purge
module load anaconda3/2025.6
conda activate neu480

mkdir -p outputs/$STORY logs

echo "=== [$STORY] acoustics ==="
python acoustics_annotation.py --story $STORY

echo "=== [$STORY] intonation ==="
bash intonation_annotation.sh $STORY

echo "=== [$STORY] word stress ==="
python word_stress_annotation.py --story $STORY

echo "=== [$STORY] done ==="