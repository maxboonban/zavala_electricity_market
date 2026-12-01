#!/bin/bash
#
# Incomplete insurance markets I0-I9 on IM3 GO-WEST (extends paper Section 8).
#
#   sbatch slurm_incomplete.sh
#
# Stage 1 is a small preflight (S=60) that exercises every experiment and every
# validation gate in a few minutes; if any Delta identity fails it aborts
# before the long run spends hours on a broken LP. Stage 2 is the headline run
# on the same instance as E1/E2 (summer, hour 18, S=500, seed 2025, eps 0.3,
# beta 0.95). Results land in outputs/results/incomplete_<tag>.json and
# logs/incomplete_<tag>.log, and are committed by an EXIT trap so a timeout
# or late failure still keeps everything computed so far.

#SBATCH --job-name=zavala_incomplete
#SBATCH --output=outputs/logs/%x_%j.out
#SBATCH --error=outputs/logs/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=batch
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8

set -euo pipefail

WORKDIR="$SLURM_SUBMIT_DIR"
cd "$WORKDIR"
mkdir -p outputs/logs outputs/results logs

LOG=outputs/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

commit_results() {
    local rc=$?
    log "Committing results (exit status ${rc}; push happens on a login node)"
    git config user.email "hrithik_nambiar@brown.edu"
    git config user.name "Hrithik Nambiar"
    git add -A outputs/results/ outputs/logs/ logs/ 2>/dev/null || true
    git commit -m "OSCAR incomplete-markets results: job ${SLURM_JOB_ID} on ${SLURMD_NODENAME} (exit ${rc})

I0-I8 on IM3 GO-WEST (summer, hour 18, S=500, seed 2025, eps 0.3, beta 0.95).
Committed by an EXIT trap, so this snapshot may be partial if rc != 0." \
      || log "[WARN] nothing new to commit"
    log ""
    log "  ############################################################"
    log "  #  RESULTS ARE COMMITTED BUT NOT PUSHED.                   #"
    log "  #  From a LOGIN node, run:                                 #"
    log "  #      cd ${WORKDIR}"
    log "  #      ./push_results.sh                                   #"
    log "  ############################################################"
    exit $rc
}
trap commit_results EXIT

log "Job ${SLURM_JOB_ID} on ${SLURMD_NODENAME}, workdir ${WORKDIR}"

# One Gurobi job at a time (academic WLS licence, 2 sessions; job 9862345).
source "${WORKDIR}/slurm_one_gurobi_job.sh"

module load miniforge3/25.3.0-3
source ${MAMBA_ROOT_PREFIX}/etc/profile.d/conda.sh
if ! conda env list | grep -q "^zavala-market "; then
    log "Creating conda env (compute nodes have no internet; if this fails,"
    log "create the env on the login node first)."
    conda create -n zavala-market python=3.11 -y
    conda run -n zavala-market pip install -r requirements.txt
fi
conda activate zavala-market

export PYTHONUNBUFFERED=TRUE
export GRB_LICENSE_FILE=$HOME/gurobi.lic
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

log "Preflight: Gurobi licence"
python - <<'PYEOF'
import sys
try:
    import gurobipy as gp
    m = gp.Model(); m.setParam("OutputFlag", 0)
    x = m.addVar(ub=1); m.setObjective(x, gp.GRB.MAXIMIZE); m.optimize()
    print(f"[preflight] Gurobi OK (v{gp.gurobi.version()}), obj = {m.objVal:.1f}")
except Exception as e:
    print(f"[preflight][FATAL] Gurobi unusable: {e}", file=sys.stderr)
    sys.exit(1)
PYEOF

TAG="incomplete_${SLURM_JOB_ID}"

# ---------------------------------------------------------------------------
# 1. Preflight at S=60: every experiment, every gate, minutes not hours.
#    I0 raises if Delta(complete) or Delta(agent swaps) is not zero, which
#    means the gap LP itself is wrong, and `set -e` stops the job here.
# ---------------------------------------------------------------------------
log "Stage 1: preflight (S=60, all experiments, reduced sweeps)"
set +e
python -u run_incomplete_experiments.py \
  --experiments I0 I1 I2 I3 I4 I5 I7 I9 \
  --scenarios 60 --eps 0.3 --beta 0.95 --seed 2025 --solver GUROBI \
  --hour-of-day 18 --season summer \
  --ad-sizes 0 1 3 5 10 20 40 60 --uplift-sizes 0 3 10 60 \
  --random-draws 2 --uplift-random-draws 1 --greedy-steps 4 \
  --i9-eps 0.3 \
  --tag "${TAG}_preflight"
rc=$?
set -e
# rc 3: finished with soft [FAIL] checks (read them, but the LPs work).
# Any other non-zero rc is a crash or I0's deliberate abort on a broken Delta
# identity, and the long run would only repeat it for hours.
if [[ $rc -eq 3 ]]; then
  log "[WARN] preflight finished with failed checks -- see logs/incomplete_${TAG}_preflight.log; continuing"
elif [[ $rc -ne 0 ]]; then
  log "[FATAL] preflight crashed (rc=$rc); not starting the long run"
  exit $rc
fi

# ---------------------------------------------------------------------------
# 2. Headline run: the same instance as E1/E2.
# ---------------------------------------------------------------------------
log "Stage 2: headline I0-I9 (S=500)"
set +e
python -u run_incomplete_experiments.py \
  --experiments I0 I1 I2 I3 I4 I5 I6 I7 I8 I9 \
  --scenarios 500 --eps 0.3 --beta 0.95 --seed 2025 --solver GUROBI \
  --hour-of-day 18 --season summer \
  --random-draws 8 --uplift-random-draws 2 --greedy-steps 12 \
  --eps-sweep 0.1 0.3 0.5 0.7 0.9 --beta-sweep 0.9 0.95 0.99 \
  --i9-eps 0.1 0.3 0.5 0.9 \
  --with-e1 \
  --tag "${TAG}_main"
rc=$?
set -e
if [[ $rc -eq 3 ]]; then
  log "[WARN] headline run finished with failed checks -- read logs/incomplete_${TAG}_main.log"
elif [[ $rc -ne 0 ]]; then
  log "[ERROR] headline run exited with rc=$rc"
  exit $rc
fi
log "All stages finished."
