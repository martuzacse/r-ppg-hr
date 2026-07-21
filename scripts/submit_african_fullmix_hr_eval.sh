#!/bin/bash
# Submit SLURM job: full-mix HR inference + JSON CMS eval on African test split.
set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/african_fullmix_hr

J=$(sbatch --parsable scripts/run_african_fullmix_hr_eval.slurm)
echo "Submitted full-mix African HR eval: job $J"
echo "Log: logs/african_fullmix_hr/fullmix_hr_${J}.log"
