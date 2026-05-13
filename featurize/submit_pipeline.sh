#!/bin/bash
set -euo pipefail

mkdir -p logs

echo "Submitting step 1 (prep — CPU)..."
JOB1=$(sbatch --parsable slurm/step1_prep.slurm)
echo "  Job ID: $JOB1"

echo "Submitting step 2 (sentence stress — GPU)..."
JOB2=$(sbatch --parsable slurm/step2_sentence_stress.slurm)
echo "  Job ID: $JOB2"

echo "Submitting step 3 (features — waits for steps 1 and 2)..."
JOB3=$(sbatch --parsable \
    --dependency=afterok:${JOB1}:${JOB2} \
    slurm/step3_features.slurm)
echo "  Job ID: $JOB3"

echo ""
echo "Pipeline submitted."