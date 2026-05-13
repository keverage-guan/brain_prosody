#!/bin/bash
#SBATCH --job-name=prosodic_contrast_analysis
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH --mail-type=fail
#SBATCH --mail-user=kg8941@princeton.edu
#SBATCH --output=results/prosodic_contrast/logs/out_%A_%a.log

N_SUBJECTS=45
SRM_K=100
POOLED=false   # set to false for three separate per-contour contrasts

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
mkdir -p results/prosodic_contrast/logs

echo "=== prosodic_contrast analysis starting ==="
echo "    N_SUBJECTS=$N_SUBJECTS  SRM_K=$SRM_K  POOLED=$POOLED"

# 5. Build optional flags
POOLED_FLAG=""
if [[ "$POOLED" == "true" ]]; then
    POOLED_FLAG="--pooled"
fi

# 6. Run prosodic contrast decoding
python main.py \
    --task prosodic_contrast \
    --n_sub $N_SUBJECTS \
    --k $SRM_K \
    $POOLED_FLAG \
    --residualize

echo "=== prosodic_contrast analysis complete ==="