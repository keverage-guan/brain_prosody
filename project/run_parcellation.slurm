#!/bin/bash
#SBATCH --job-name=parcellation_neuro_analysis
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH --mail-type=fail
#SBATCH --mail-user=kg8941@princeton.edu
#SBATCH --output=results/parcellation/logs/out_%A_%a.log

N_SUBJECTS=45
# nilearn will download the atlas here on first run, then use the cache
PARCEL_DATA_DIR=/scratch/network/kg8941/brain_prosody/project/schaefer_atlas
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
mkdir -p results/parcellation/logs

echo "=== parcellation neuro_analysis starting ==="

# 6. Run parcellation analysis
python main.py \
    --task parcellation \
    --n_sub $N_SUBJECTS \
    --schaefer_data_dir $PARCEL_DATA_DIR \
    --residualize \
    --n_rois 800 \
    --k 70

echo "=== parcellation neuro_analysis complete ==="