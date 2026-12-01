#!/bin/bash
#
# Submit SLURM scripts so they run ONE AFTER ANOTHER, never at the same time.
#
#   ./submit_chain.sh slurm_tail.sh slurm_im3.sh slurm_incomplete.sh
#   STAGES=main ./submit_chain.sh slurm_tail.sh      # env vars pass through
#
# Why: the Gurobi licence is an academic WLS licence, which allows two
# concurrent sessions. On 2026-12-01 three jobs submitted together shared it;
# one lost its session mid-run and silently skipped 734 instances (job
# 9862345, docs/EXPERIMENT_LOG.md). Each job here starts only after the
# previous one has ENDED (afterany: success or failure), so a failed job
# never strands the rest of the chain.
#
# Run on a login node. When the chain is done, run ./push_results.sh once.

set -euo pipefail
cd "$(dirname "$0")"

if [[ $# -eq 0 ]]; then
    echo "usage: ./submit_chain.sh script1.sh [script2.sh ...]" >&2
    exit 1
fi
for script in "$@"; do
    [[ -f "$script" ]] || { echo "[FAIL] no such script: $script" >&2; exit 1; }
done

prev=""
for script in "$@"; do
    if [[ -z "$prev" ]]; then
        jid=$(sbatch --parsable "$script")
        echo "$script -> job $jid (starts when scheduled)"
    else
        jid=$(sbatch --parsable --dependency=afterany:"$prev" "$script")
        echo "$script -> job $jid (starts after job $prev ends)"
    fi
    prev="${jid%%;*}"
done
echo
echo "Watch with:  squeue -u \$USER"
echo "When the last job has finished:  ./push_results.sh"
