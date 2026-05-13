#!/bin/bash
#SBATCH --job-name=tone_decoding_neuro_analysis
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH --mail-type=fail
#SBATCH --mail-user=kg8941@princeton.edu
#SBATCH --output=results/tone_decoding/logs/out_%A_%a.log

N_SUBJECTS=45
K=70           # set to use SRM space; k=0 for voxel space
RESULTS_DIR=results

# 1. Load environment
module purge
module load anaconda3/2025.6
conda activate neu480

# 2. Environment exports
export HF_HOME=/scratch/network/kg8941/hf_models
export HUGGINGFACE_HUB_CACHE=/scratch/network/kg8941/hf_models/hub
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# 3. Tell joblib/numpy how many cores they have
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK

# 4. Create logs directory if it doesn't exist
mkdir -p results/tone_decoding/logs

echo "=== tone_decoding neuro_analysis starting ==="

# 5. Run tone decoding (SRM space — drop --k to decode in voxel space instead)
python main.py \
    --task tone_decoding \
    --n_sub $N_SUBJECTS \
    --k $K \
    --residualize

echo "=== tone_decoding neuro_analysis complete ==="
