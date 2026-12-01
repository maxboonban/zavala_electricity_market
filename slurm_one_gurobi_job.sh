# Sourced by every slurm_*.sh that uses Gurobi, after `log` is defined.
#
# ONE Gurobi job at a time. The licence is an academic WLS licence: two
# concurrent sessions, and a session outlives its process by 5 minutes.
# On 2026-12-01 three Gurobi jobs ran at once (9862318, 9862345, 9862348).
# Once the WLS overage grace ran out, the server refused job 9862345's
# session; every later solve in that process failed, 734 instances were
# skipped, and the job still exited 0 (docs/EXPERIMENT_LOG.md, 2026-12-01).
#
# If one of your zavala jobs that was submitted EARLIER is already running,
# this job stops now instead of running on a licence it cannot hold. The
# earlier job always wins, so two jobs that start together never both quit.
# To queue several jobs safely use ./submit_chain.sh, which makes each job
# wait for the previous one to finish.
_others=$(squeue -u "$USER" -h -t RUNNING -o "%A %j" 2>/dev/null \
          | awk -v me="${SLURM_JOB_ID}" '$2 ~ /^zavala/ && ($1 + 0) < (me + 0)' \
          || true)
if [[ -n "${_others}" ]]; then
    log "[FATAL] an earlier Gurobi job of yours is still running:"
    log "        ${_others}"
    log "        The academic WLS licence allows 2 concurrent sessions, and"
    log "        running beside another job is what destroyed job 9862345."
    log "        Resubmit after it:  sbatch --dependency=afterany:<jobid> <script>"
    log "        or queue everything with ./submit_chain.sh"
    exit 4
fi
unset _others
