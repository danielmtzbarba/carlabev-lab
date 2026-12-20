#!/bin/bash
# Cluster PoC validation suite for CarlaBEV + carlabev-lab.
#
# Interactive session (recommended for PoC):
#   srun --nodes=1 --ntasks=1 --cpus-per-task=14 --gres=gpu:1 --time=02:00:00 --pty bash
#   export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 SDL_VIDEODRIVER=dummy
#   uv run --locked drl validate --checks all --steps 1000000 --reward-modes clip normalize --num-envs 14
#
# Batch submission:
#   mkdir -p logs
#   sbatch infra/slurm/validate_poc.sh
#   CHECKS="env cache vector resume eval" sbatch infra/slurm/validate_poc.sh
#   CHECKS="algo" STEPS=1000000 REWARD_MODES="clip normalize" sbatch infra/slurm/validate_poc.sh
#SBATCH --job-name=carlabev_validate
#SBATCH --output=logs/validate_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --mem-per-cpu=4000
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00

set -euo pipefail

export PYTHONUNBUFFERED=1 SDL_VIDEODRIVER=dummy
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR}"

DRL="${SLURM_SUBMIT_DIR}/.venv/bin/drl"
if [[ ! -x "${DRL}" ]]; then
    DRL="uv run --offline --no-sync --locked drl"
fi

read -ra checks <<<"${CHECKS:-all}"
read -ra reward_modes <<<"${REWARD_MODES:-clip normalize}"
read -ra profiles <<<"${PROFILES:-no_traffic}"

extra=()
if [[ -n "${OUT:-}" ]]; then
    extra+=(--out "${OUT}")
fi
if [[ -n "${LIBRARY:-}" ]]; then
    # Stage frozen library onto node-local NVMe ($TMPDIR) when available.
    if [[ -n "${TMPDIR:-}" && -d "${TMPDIR}" ]]; then
        base="$(basename "${LIBRARY}")"
        manifest="${LIBRARY%.db}.manifest.json"
        cp "${LIBRARY}" "${TMPDIR}/${base}"
        [[ -f "${manifest}" ]] && cp "${manifest}" "${TMPDIR}/${base%.db}.manifest.json"
        extra+=(--library "${TMPDIR}/${base}")
    else
        extra+=(--library "${LIBRARY}")
    fi
fi

if [[ -n "${SCENES_PER_PROFILE:-}" ]]; then
    extra+=(--scenes-per-profile "${SCENES_PER_PROFILE}")
fi

# shellcheck disable=SC2086
srun ${DRL} validate \
    --checks "${checks[@]}" \
    --vector "${VECTOR:-async}" \
    --num-envs "${SLURM_CPUS_PER_TASK}" \
    --eval-envs "${EVAL_ENVS:-8}" \
    --shards "${SHARDS:-${SLURM_CPUS_PER_TASK}}" \
    --steps "${STEPS:-1000000}" \
    --eval-every "${EVAL_EVERY:-200000}" \
    --reward-modes "${reward_modes[@]}" \
    --profiles "${profiles[@]}" \
    "${extra[@]}"
