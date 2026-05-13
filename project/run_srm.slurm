#!/bin/bash
#SBATCH --job-name=neuro_analysis
#SBATCH --array=0-5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=00:30:00
#SBATCH --mail-type=fail
#SBATCH --mail-user=kg8941@princeton.edu
#SBATCH --output=results/srm/logs/out_%A_%a.log

# Define the k values for the array
# K_VALUES=(2 3 4 5 6 7 8 9 10 12 15 20 30 50)
K_VALUES=(40 60 70 80 90 100)
N_SUBJECTS=45
K_VAL=${K_VALUES[$SLURM_ARRAY_TASK_ID]}

# 1. Load environment
module purge
module load anaconda3/2025.6
conda activate neu480

# 2. Environment exports (matching template)
export HF_HOME=/scratch/network/kg8941/hf_models
export HUGGINGFACE_HUB_CACHE=/scratch/network/kg8941/hf_models/hub
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# 3. Create logs directory if it doesn't exist
mkdir -p results/srm/logs

echo "=== [k=$K_VAL] neuro_analysis starting ==="

# 4. Run the script for SRM
python main.py --task srm --k $K_VAL --n_sub $N_SUBJECTS