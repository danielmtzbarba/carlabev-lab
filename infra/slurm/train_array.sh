#!/bin/bash
# One task per experiment and seed. Submit from the repository root after
# `mkdir -p logs` (Slurm does not create it), e.g.
#   STUDY=navigation_difficulty EXPERIMENTS="exp_1 exp_2 exp_3 exp_4" \
#   SEEDS="2 3 5 7 11 13 17 19 23 29" sbatch --array=0-39 infra/slurm/train_array.sh
# A learner that learns from demonstrations (bc) also needs DATASET=DIR.
# Resubmitting a task resumes it from its last checkpoint, or from step 0 if it
# has none yet. A finished task is left as it is.
#SBATCH --job-name=carlabev_train
#SBATCH --output=logs/train_%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --mem-per-cpu=4000
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00

set -euo pipefail

: "${STUDY:?}" "${EXPERIMENTS:?}" "${SEEDS:?}"
read -ra experiments <<<"${EXPERIMENTS}"
read -ra seeds <<<"${SEEDS}"
count=$((${#experiments[@]} * ${#seeds[@]}))
index="${SLURM_ARRAY_TASK_ID}"
if ((index >= count)); then
    echo "Task ${index} is out of range: ${count} runs." >&2
    exit 1
fi
experiment="${experiments[index / ${#seeds[@]}]}"
seed="${seeds[index % ${#seeds[@]}]}"

export PYTHONUNBUFFERED=1 SDL_VIDEODRIVER=dummy
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR}"

DRL="${SLURM_SUBMIT_DIR}/.venv/bin/drl"
if [[ ! -x "${DRL}" ]]; then
    DRL="uv run --offline --no-sync --locked drl"
fi

resume=()
if [[ -f "runs/${STUDY}/${experiment}/seed_${seed}/config.yaml" ]]; then
    resume=(--resume)
fi

extra=()
if [[ -n "${FINAL_EVAL_EPISODES:-}" ]]; then
    extra+=(--final-eval-episodes "${FINAL_EVAL_EPISODES}")
fi
if [[ -n "${DATASET:-}" ]]; then
    extra+=(--dataset "${DATASET}")
fi

# shellcheck disable=SC2086
srun ${DRL} train "${STUDY}" "${experiment}" --seed "${seed}" \
    --num-envs "${SLURM_CPUS_PER_TASK}" \
    "${extra[@]}" \
    "${resume[@]}"
