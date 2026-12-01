#!/bin/bash
#
# Tail-welfare experiments W0-W6 for the risk-aware clearing paper.
#
#   sbatch slurm_tail.sh
#
# Produces, under outputs/results/ and figures/tail/:
#   - tail_<tag>_main.json      W0-W6 at the headline configuration
#   - tail_<tag>_rampext.json   same, WITH the start-up constraint (extension)
#   - tail_<tag>_beta99.json    robustness at beta = 0.99
#   - six PDF/PNG figure pairs
# and pushes all of it back to the hrithik_final branch.

#SBATCH --job-name=zavala_tail
#SBATCH --output=outputs/logs/%x_%j.out
#SBATCH --error=outputs/logs/%x_%j.err
#SBATCH --time=14:00:00
#SBATCH --partition=batch
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8

set -euo pipefail

WORKDIR="$SLURM_SUBMIT_DIR"
cd "$WORKDIR"
mkdir -p outputs/logs outputs/results logs figures/tail

LOG=outputs/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

# This job runs for hours. If a late stage fails, or SLURM cancels us at the
# walltime, everything computed up to that point must still be committed --
# otherwise a failure in the figure step throws away a night of solving. The
# commit therefore runs from an EXIT trap, not from the end of the script.
commit_results() {
    local rc=$?
    log "Committing results (exit status ${rc}; push happens on a login node)"
    git config user.email "hrithik_nambiar@brown.edu"
    git config user.name "Hrithik Nambiar"
    git add -A outputs/results/ outputs/logs/ logs/ figures/ 2>/dev/null || true
    git commit -m "OSCAR tail-welfare results: job ${SLURM_JOB_ID} on ${SLURMD_NODENAME} (exit ${rc})

W0-W7 at S=${S:-?}, ${SEEDS:-?} paired seeds, eps=${EPS:-?}, beta=${BETA:-?}.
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

# Which stages to run; default all three. Re-run only the headline with
#   STAGES=main sbatch slurm_tail.sh
STAGES="${STAGES:-main rampext beta99}"
want() { [[ " ${STAGES} " == *" $1 "* ]]; }
log "Stages: ${STAGES}"

module load miniforge3/25.3.0-3
source ${MAMBA_ROOT_PREFIX}/etc/profile.d/conda.sh

if ! conda env list | grep -q "^zavala-market "; then
    log "Creating conda env (NOTE: compute nodes have no internet; if this"
    log "fails, create the env on the login node first)."
    conda create -n zavala-market python=3.11 -y
    conda run -n zavala-market pip install -r requirements.txt
fi
conda activate zavala-market

export PYTHONUNBUFFERED=TRUE
export GRB_LICENSE_FILE=$HOME/gurobi.lic
# Gurobi threads are set per solve; keep BLAS from oversubscribing the node.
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

TAG="tail_${SLURM_JOB_ID}"
S=500
SEEDS=30
SWEEP_SEEDS=15
BETA=0.95
EPS=0.3

# ---------------------------------------------------------------------------
# 1. Headline run. --check-reference asserts the vectorised model in
#    tail_model.py reproduces the verified zavala_cvar before anything is
#    reported from it.
#
#    NOTE the 0.4 in --asymmetry-levels. W2 sweeps `ramp_premium` while
#    `backdown_discount` is held at 0.40, and for thermal units
#        dgp = ramp_premium * mc        dgn = backdown_discount * mc
#    so ramp_premium = 0.4 is the one level where dgp == dgn EXACTLY: fully
#    symmetric deviation prices. That is the control the sweep was missing.
#    Its level 0.0 is NOT a null -- there dgp floors at 0.50 while dgn reaches
#    0.4 x 110 = 44 for peakers, i.e. asymmetry in REVERSE, which is why it
#    still shows a 1,844 gain. The 0.4 point separates the two mechanisms:
#    whatever gain survives there is pure CVaR quantile repositioning (the
#    same effect found in IM3), and everything above it is the asymmetry
#    channel this paper claims. See docs/EXPERIMENT_LOG.md 2026-11-19.
# ---------------------------------------------------------------------------
if want main; then
log "W0-W7 headline (S=${S}, ${SEEDS} seeds, eps=${EPS}, beta=${BETA})"
# No `|| log` here on purpose: if this stage aborts (dead licence, or 25
# failed instances in a row) the job must FAIL, not carry on to exit 0.
python -u run_tail_experiments.py \
  --experiments W0 W1 W2 W3 W4 W5 W6 W7 \
  --scenarios $S --seeds $SEEDS --sweep-seeds $SWEEP_SEEDS \
  --eps $EPS --beta $BETA --solver GUROBI \
  --ramp-premium 1.0 --backdown-discount 0.40 --adequacy 1.12 --voll 1000 \
  --asymmetry-levels 0.0 0.25 0.4 0.5 1.0 2.0 4.0 \
  --adequacy-levels 0.95 1.00 1.05 1.12 1.20 1.30 \
  --voll-levels 200 500 1000 2000 5000 \
  --eps-levels 0.0 0.1 0.2 0.3 0.5 0.7 0.9 \
  --stress-prob-levels 0.02 0.06 0.12 0.22 0.35 \
  --stress-depth-levels -0.5 -1.2 -1.9 -2.8 -3.6 \
  --correlation-levels 0.1 0.4 0.7 0.9 0.98 \
  --outage-levels 0.0 0.1 0.3 0.5 0.7 \
  --check-reference \
  --tag "${TAG}_main"
fi

# ---------------------------------------------------------------------------
# 2. Start-up (ramp-limit) extension. This adds G_i(w) - g_i <= ramp_cap_i,
#    which is NOT in the paper's Eq. (63)-(65). It is the only channel through
#    which the day-ahead position can change unserved energy, so it is run and
#    reported separately rather than mixed into the headline.
# ---------------------------------------------------------------------------
if want rampext; then
log "W0-W6 with the start-up constraint (EXTENSION, reported separately)"
python -u run_tail_experiments.py \
  --experiments W0 W1 W2 W5 \
  --scenarios $S --seeds $SEEDS --sweep-seeds $SWEEP_SEEDS \
  --eps $EPS --beta $BETA --solver GUROBI \
  --ramp-premium 1.0 --backdown-discount 0.40 --adequacy 1.12 --voll 1000 \
  --ramp-limit-frac 0.03 \
  --asymmetry-levels 0.0 0.5 1.0 2.0 4.0 \
  --tag "${TAG}_rampext" \
  || log "[WARN] ramp-extension arm failed; headline results above are unaffected"
fi

# ---------------------------------------------------------------------------
# 3. Tail-level robustness: the whole story should not hinge on beta = 0.95.
# ---------------------------------------------------------------------------
if want beta99; then
log "Robustness at beta = 0.99"
python -u run_tail_experiments.py \
  --experiments W0 W1 W2 \
  --scenarios $S --seeds $SWEEP_SEEDS --sweep-seeds $SWEEP_SEEDS \
  --eps $EPS --beta 0.99 --solver GUROBI \
  --ramp-premium 1.0 --backdown-discount 0.40 --adequacy 1.12 --voll 1000 \
  --asymmetry-levels 0.0 0.5 1.0 2.0 4.0 \
  --tag "${TAG}_beta99" \
  || log "[WARN] beta=0.99 arm failed; headline results above are unaffected"
fi

# ---------------------------------------------------------------------------
# 4. Figures
# ---------------------------------------------------------------------------
# Figures are re-renderable from the JSON at any time, so a failure here must
# never cost the solve. Both are non-fatal.
log "Rendering figures"
if want main; then
python -u plot_tail_figures.py \
  --result "outputs/results/tail_${TAG}_main.json" \
  --outdir figures/tail \
  || log "[WARN] main figures failed; re-render locally from the JSON"
fi
if want rampext; then
python -u plot_tail_figures.py \
  --result "outputs/results/tail_${TAG}_rampext.json" \
  --outdir figures/tail_rampext \
  || log "[WARN] rampext figures failed; re-render locally from the JSON"
fi

# ---------------------------------------------------------------------------
# 5. Commit happens in the EXIT trap installed at the top, so that a failure
#    in any stage above still preserves what was computed.
# ---------------------------------------------------------------------------
log "All stages finished."

log "Done."
