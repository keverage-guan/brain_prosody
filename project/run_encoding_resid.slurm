#!/bin/bash
#SBATCH --job-name=encoding_resid_neuro_analysis
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=01:00:00
#SBATCH --mail-type=fail
#SBATCH --mail-user=kg8941@princeton.edu
#SBATCH --output=results/encoding/logs/out_%A_%a.log

N_SUBJECTS=45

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
mkdir -p results/encoding/logs

echo "=== encoding residualized neuro_analysis starting ==="

# 4. Run the script for encoding
python main.py --task encoding --n_sub $N_SUBJECTS --residualize --k 0