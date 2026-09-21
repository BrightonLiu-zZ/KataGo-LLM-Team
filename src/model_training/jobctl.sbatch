#!/usr/bin/env bash
# Book the shared GPU through Slurm, then run a jobctl stage inside the
# long-lived CUDA container.
#
# Why a shim and not a plain Slurm job: this node has no pyxis/enroot/
# apptainer, and the training stack (CUDA 12.9, vLLM 0.25.1+cu129, FlashInfer
# JIT for sm_120) exists only inside the `exp05` container. Slurm therefore
# cannot launch the work itself. What it can do — and what this script is for
# — is hold the `gpushare` reservation so that `squeue` reflects who actually
# owns the card, and so other users' jobs queue instead of being scheduled on
# top of a card that is already full.
#
# Consequence to keep in mind: ProctrackType=proctrack/linuxproc cannot see a
# `docker exec` process (its parent is the containerd shim, owned by root), so
# Slurm can neither account for nor kill the trainer. This script closes that
# gap by translating job termination into the project's own PAUSE protocol:
# the trainer checkpoints and exits 0 on its own. Never leave a stage running
# without this shim, or a cancelled job leaves ~90 GB of orphaned VRAM.
#
# Usage:
#   sbatch src/model_training/jobctl.sbatch <stage> [args...]
#
# The reservation below is 3 of the node's 4 `gpushare` shares: this run holds
# ~93 GB of the 98 GB card, so 3 is the smallest honest booking that still
# schedules while another user already holds the 4th share. When the card is
# genuinely free, book the whole thing instead:
#   sbatch --gres=gpushare:4 src/model_training/jobctl.sbatch grpo
#
#SBATCH --job-name=katago
#SBATCH --partition=gpu
#SBATCH --gres=gpushare:3
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:TERM@900
#SBATCH --output=/home/tyliu/katago_workspace/runs/.jobctl/slurm/%x-%j.out
#SBATCH --error=/home/tyliu/katago_workspace/runs/.jobctl/slurm/%x-%j.err

set -uo pipefail

REPO="/home/tyliu/katago_workspace"
JOBCTL="${REPO}/src/model_training/jobctl.sh"
CONTAINER="${CONTAINER:-exp05}"
STAGE="${1:-grpo}"; shift || true
STATE_DIR="${REPO}/runs/.jobctl/${STAGE}"

POLL_SECONDS="${POLL_SECONDS:-60}"
# How long the stage may take to come up: loading the 16 GB base model, the
# FlashInfer autotune and the CUDA-graph capture together take a few minutes.
READY_TIMEOUT="${READY_TIMEOUT:-900}"
# Consecutive inconclusive liveness checks tolerated before giving up. A single
# check is not trustworthy: `docker exec` can fail transiently while the
# container loads weights under memory pressure, and job 2116 died exactly that
# way — one failed probe 30 s in ended the Slurm job while training ran on,
# leaving the work outside the queue again.
MAX_UNKNOWN="${MAX_UNKNOWN:-10}"
# How long to wait for the trainer to reach the end of its step. A pause asked
# for during an eval pass only lands when the eval finishes — that can be hours.
DRAIN_SECONDS="${DRAIN_SECONDS:-14400}"

cd "$REPO" || exit 1

log() { echo "[slurm-shim $(date -u +%FT%TZ)] $*"; }

# Three-valued on purpose. "unknown" (the pid is not answering but no exit code
# was ever written) is a failed probe, not a finished job, and must not end the
# reservation.
stage_state() {
    local pid; pid="$(cat "${STATE_DIR}/pid" 2>/dev/null || true)"
    if [[ -z "$pid" ]]; then echo unknown; return; fi
    if docker exec "$CONTAINER" kill -0 "$pid" >/dev/null 2>&1; then
        echo running
    elif [[ -s "${STATE_DIR}/exit_code" ]]; then
        echo stopped
    else
        echo unknown
    fi
}

wait_until_up() {
    local deadline=$(( SECONDS + READY_TIMEOUT ))
    while (( SECONDS < deadline )); do
        [[ "$(stage_state)" == "running" ]] && return 0
        sleep 10
    done
    return 1
}

drain() {
    log "termination requested -> pausing stage '$STAGE'"
    bash "$JOBCTL" pause "$STAGE" || log "WARNING: pause command failed"
    local waited=0
    while [[ "$(stage_state)" != "stopped" ]] && (( waited < DRAIN_SECONDS )); do
        sleep 15; waited=$(( waited + 15 ))
    done
    if [[ "$(stage_state)" == "stopped" ]]; then
        log "'$STAGE' stopped cleanly after ${waited}s"
    else
        log "WARNING: '$STAGE' has not stopped after ${waited}s; the PAUSE flag is"
        log "         set, so it will still checkpoint and exit on its own."
    fi
    exit 0
}
trap drain TERM INT

log "job ${SLURM_JOB_ID:-?} on $(hostname), stage=${STAGE}"

if [[ "$(stage_state)" == "running" ]]; then
    # Adopting matters: it puts a stage that is already on the card under a
    # Slurm reservation without interrupting it, so no training is thrown away
    # just to get the booking right.
    log "stage '$STAGE' is already running (pid $(cat "${STATE_DIR}/pid")) -> adopting, not restarting"
elif [[ -s "${STATE_DIR}/pid" ]]; then
    log "existing state found -> jobctl resume ${STAGE}"
    bash "$JOBCTL" resume "$STAGE" "$@" || { log "resume failed"; exit 1; }
    wait_until_up || { log "ERROR: stage did not come up within ${READY_TIMEOUT}s; see ${STATE_DIR}/log"; exit 1; }
else
    log "no existing state -> jobctl start ${STAGE}"
    bash "$JOBCTL" start "$STAGE" "$@" || { log "start failed"; exit 1; }
    wait_until_up || { log "ERROR: stage did not come up within ${READY_TIMEOUT}s; see ${STATE_DIR}/log"; exit 1; }
fi

log "holding the reservation; polling every ${POLL_SECONDS}s"

# `wait` would return at once (the trainer is not this script's child), so poll.
unknown_strikes=0
while true; do
    case "$(stage_state)" in
        running)
            unknown_strikes=0 ;;
        stopped)
            log "stage finished (exit_code=$(cat "${STATE_DIR}/exit_code" 2>/dev/null))"
            break ;;
        unknown)
            unknown_strikes=$(( unknown_strikes + 1 ))
            log "liveness check inconclusive (${unknown_strikes}/${MAX_UNKNOWN})"
            if (( unknown_strikes >= MAX_UNKNOWN )); then
                log "giving up after ${MAX_UNKNOWN} inconclusive checks; releasing the reservation"
                break
            fi ;;
    esac
    sleep "$POLL_SECONDS"
done

bash "$JOBCTL" status "$STAGE" 2>&1 | tail -5
