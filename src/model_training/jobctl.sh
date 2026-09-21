#!/usr/bin/env bash
# One control plane for every long-running exp06 job (ADR 0007, "Operations").
#
#   bash src/model_training/jobctl.sh start   <stage> [extra args...]
#   bash src/model_training/jobctl.sh pause   <stage>
#   bash src/model_training/jobctl.sh resume  <stage>
#   bash src/model_training/jobctl.sh status  [stage]
#   bash src/model_training/jobctl.sh stop    <stage>      # hard stop, no resume
#   bash src/model_training/jobctl.sh logs    <stage> [n]
#
# Stages: label | sft-rules | sft-play | grpo | ladder
#
# The GPU is shared and we have no sudo. Every job here can be given back
# within one training step (trainers) or one chunk (labelling / ladder):
#
#   * trainers (`sft-rules`, `sft-play`, `grpo`) run under
#     run_with_restart.sh; `pause` touches <output_dir>/PAUSE, PauseCallback
#     checkpoints and exits 0, the wrapper does not relaunch. `resume` removes
#     the flag and relaunches with RESUME_FROM=auto and the SAME W&B run id,
#     so the curve is continuous.
#   * chunked jobs (`label`, `ladder`) write one output file per chunk;
#     `pause` SIGTERMs the process group, `resume` re-runs the identical
#     command, which skips every chunk whose output already exists.
#
# Everything runs inside the training container (default `exp05`) via
# `docker exec`, because KataGo, vLLM and torch only work there; the repo is
# bind-mounted at /workspace, so state files are visible from the host. Run
# this script from the repo root on the host (it also works from inside the
# container, where it skips the docker indirection).
#
# Environment: CONTAINER (default exp05), WORKDIR (default /workspace),
# JOBCTL_ENV (extra "K=V K=V" exported into the job, e.g. JOBCTL_ENV="SMOKE=1").

set -uo pipefail

CONTAINER="${CONTAINER:-exp05}"
WORKDIR="${WORKDIR:-/workspace}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JOBCTL_ROOT="${REPO_ROOT}/runs/.jobctl"
STAGES="label sft-rules sft-play grpo ladder"

cd "$REPO_ROOT" || exit 2

usage() {
    sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 2
}

die() { echo "[jobctl] $*" >&2; exit 2; }

in_container() { [[ -f /.dockerenv ]]; }

# Run a command inside the training container (foreground, output to stdout).
crun() {
    if in_container; then
        bash -lc "cd ${WORKDIR} 2>/dev/null || cd ${REPO_ROOT}; $*"
    else
        docker exec -i "$CONTAINER" bash -lc "cd ${WORKDIR}; $*"
    fi
}

container_up() {
    in_container && return 0
    docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"
}

# ---------------------------------------------------------------- stage table
# Every stage resolves to: KIND (trainer|chunked), the command line, and the
# environment the command needs.
stage_kind() {
    case "$1" in
        sft-rules|sft-play|grpo) echo trainer ;;
        label|ladder) echo chunked ;;
        *) echo "" ;;
    esac
}

stage_env() {
    local extra="${JOBCTL_ENV:-}"
    case "$1" in
        sft-rules) echo "TRAIN_SCRIPT=src/model_training/train_sft_v6.py SFT_STAGE=rules $extra" ;;
        sft-play)  echo "TRAIN_SCRIPT=src/model_training/train_sft_v6.py SFT_STAGE=play $extra" ;;
        grpo)      echo "TRAIN_SCRIPT=src/model_training/train_grpo_v6.py $extra" ;;
        *)         echo "$extra" ;;
    esac
}

stage_cmd() {
    case "$1" in
        sft-rules|sft-play|grpo) echo "bash src/model_training/run_with_restart.sh" ;;
        label)  echo "python src/data_acquiring/katago_label.py" ;;
        ladder) echo "python src/eval/ladder.py" ;;
        *) echo "" ;;
    esac
}

# The run directory a trainer will write to; asked of the trainer itself so
# there is exactly one source of truth (CLAUDE.md: OUTPUT_DIR lives in the
# script). Chunked stages take theirs from --out-dir / --results-dir.
resolve_output_dir() {
    local stage="$1"; shift
    local env_str script
    env_str="$(cat "$(state_dir "$stage")/env" 2>/dev/null)"
    [[ -z "$env_str" ]] && env_str="$(stage_env "$stage")"
    script="$(sed -n 's/.*TRAIN_SCRIPT=\([^ ]*\).*/\1/p' <<< "$env_str")"
    if [[ -n "$script" ]]; then
        crun "$env_str python $script --print-output-dir" 2>/dev/null | tr -d '\r' | tail -1
        return
    fi
    # chunked: --out-dir <path> in the arguments
    local prev="" arg
    for arg in "$@"; do
        if [[ "$prev" == "--out-dir" || "$prev" == "--results-dir" ]]; then echo "$arg"; return; fi
        prev="$arg"
    done
    echo ""
}

state_dir() { echo "${JOBCTL_ROOT}/$1"; }
sfile() { echo "$(state_dir "$1")/$2"; }
sread() { local f; f="$(sfile "$1" "$2")"; [[ -f "$f" ]] && cat "$f" || echo ""; }

pid_alive() {
    local pid="$1"
    [[ -z "$pid" ]] && return 1
    if in_container; then
        kill -0 "$pid" 2>/dev/null
    else
        docker exec "$CONTAINER" kill -0 "$pid" >/dev/null 2>&1
    fi
}

newest_step() {
    local out="$1"
    [[ -z "$out" || ! -d "$out" ]] && { echo ""; return; }
    local ck
    ck="$(ls -d "${out}"/checkpoint-* 2>/dev/null \
        | awk -F'checkpoint-' '{print $2, $0}' | sort -n | tail -1 | cut -d' ' -f2-)"
    [[ -z "$ck" ]] && { echo ""; return; }
    python3 - "$ck" <<'PY' 2>/dev/null || basename "$ck"
import json, os, sys
ck = sys.argv[1]
try:
    st = json.load(open(os.path.join(ck, "trainer_state.json")))
    print(f"{st['global_step']} (checkpoint dir: {os.path.basename(ck)})")
except Exception:
    print(os.path.basename(ck))
PY
}

# ------------------------------------------------------------------- commands
do_start() {
    local stage="$1"; shift
    local kind; kind="$(stage_kind "$stage")"
    [[ -z "$kind" ]] && die "unknown stage '$stage' (stages: $STAGES)"
    container_up || die "container '$CONTAINER' is not running (docker start $CONTAINER)"

    local sd; sd="$(state_dir "$stage")"
    mkdir -p "$sd"
    # Freeze the resolved environment: `resume` must relaunch the job that was
    # started, not whatever JOBCTL_ENV happens to be exported at resume time.
    stage_env "$stage" > "$sd/env"

    local pid; pid="$(sread "$stage" pid)"
    if pid_alive "$pid"; then
        echo "[jobctl] $stage is already running (pid $pid)"; return 0
    fi

    local out_dir
    out_dir="$(resolve_output_dir "$stage" "$@")"
    [[ -n "$out_dir" ]] && echo "$out_dir" > "$sd/output_dir"

    if [[ "$kind" == "trainer" && -n "$out_dir" && -e "${REPO_ROOT}/${out_dir}/PAUSE" ]]; then
        die "$stage is paused (${out_dir}/PAUSE). Use 'jobctl.sh resume $stage'."
    fi

    # One W&B run id per stage, reused by every restart and every resume, so a
    # paused-and-resumed stage is a single continuous curve.
    local wandb_id; wandb_id="$(sread "$stage" wandb_id)"
    if [[ -z "$wandb_id" && "$kind" == "trainer" ]]; then
        wandb_id="$(python3 -c 'import secrets; print(secrets.token_hex(4))')"
        echo "$wandb_id" > "$sd/wandb_id"
    fi

    local args=""
    if [[ $# -gt 0 ]]; then
        args="$(printf ' %q' "$@")"
        printf '%s\n' "$args" > "$sd/args"
    else
        args="$(sread "$stage" args)"
    fi

    launch "$stage" "$kind" "$wandb_id" "$args"
}

launch() {
    local stage="$1" kind="$2" wandb_id="$3" args="$4"
    local sd rel_sd
    sd="$(state_dir "$stage")"
    rel_sd="runs/.jobctl/${stage}"
    mkdir -p "$sd"

    {
        echo '#!/usr/bin/env bash'
        echo "# generated by jobctl.sh — $(date -u +%FT%TZ)"
        echo "cd ${WORKDIR} || cd ${REPO_ROOT} || exit 2"
        echo "export PYTHONUNBUFFERED=1"
        [[ -n "$wandb_id" ]] && echo "export WANDB_RUN_ID=${wandb_id} WANDB_RESUME=allow"
        local kv
        for kv in $(cat "$sd/env" 2>/dev/null || stage_env "$stage"); do echo "export $kv"; done
        echo "echo \$\$ > ${rel_sd}/pid"
        echo "date -u +%FT%TZ > ${rel_sd}/started_at"
        echo "exec $(stage_cmd "$stage")${args} >> ${rel_sd}/log 2>&1"
    } > "$sd/run.sh"
    chmod +x "$sd/run.sh"
    rm -f "$sd/exit_code"

    # setsid: the job becomes its own process group, so `pause`/`stop` can
    # signal the whole tree (trainer + vLLM workers + KataGo children).
    local launcher="setsid bash ${rel_sd}/run.sh; echo \$? > ${rel_sd}/exit_code"
    if in_container; then
        nohup bash -lc "cd ${REPO_ROOT}; $launcher" >/dev/null 2>&1 &
    else
        docker exec -d "$CONTAINER" bash -lc "cd ${WORKDIR}; $launcher"
    fi

    # the pid file is written by the job itself; wait briefly for it
    local i
    for i in $(seq 1 40); do
        [[ -s "$sd/pid" ]] && break
        read -r -t 0.25 < /dev/zero 2>/dev/null || true
    done
    echo "[jobctl] started $stage (pid $(sread "$stage" pid), wandb_id ${wandb_id:-n/a})"
    echo "         log: $(state_dir "$stage")/log"
}

do_pause() {
    local stage="$1"
    local kind; kind="$(stage_kind "$stage")"
    [[ -z "$kind" ]] && die "unknown stage '$stage'"
    local pid; pid="$(sread "$stage" pid)"
    local out_dir; out_dir="$(sread "$stage" output_dir)"

    if [[ "$kind" == "trainer" ]]; then
        [[ -z "$out_dir" ]] && die "no output_dir recorded for $stage — was it started by jobctl?"
        # The run directory is created by the trainer, which runs as root inside
        # the container, so the host user cannot write into it (CLAUDE.md,
        # "File permission issue"). Set the flag from inside.
        crun "mkdir -p ${out_dir} && touch ${out_dir}/PAUSE" >/dev/null \
            || die "could not set the PAUSE flag in ${out_dir}"
        [[ -e "${REPO_ROOT}/${out_dir}/PAUSE" ]] \
            || die "PAUSE flag not visible at ${REPO_ROOT}/${out_dir}/PAUSE"
        echo "[jobctl] PAUSE flag set at ${out_dir}/PAUSE"
        if pid_alive "$pid"; then
            echo "         the trainer stops at the end of the current step "
            echo "         (up to a few minutes for GRPO); watch 'jobctl.sh status $stage'."
        else
            echo "         (nothing running; the flag will hold the next start)"
        fi
    else
        if pid_alive "$pid"; then
            if in_container; then kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"
            else docker exec "$CONTAINER" bash -lc "kill -TERM -- -$pid 2>/dev/null || kill -TERM $pid"; fi
            echo "[jobctl] SIGTERM sent to $stage (pid $pid); finished chunks are kept"
        else
            echo "[jobctl] $stage is not running"
        fi
        touch "$(sfile "$stage" paused)"
    fi
}

do_resume() {
    local stage="$1"; shift
    local kind; kind="$(stage_kind "$stage")"
    [[ -z "$kind" ]] && die "unknown stage '$stage'"
    container_up || die "container '$CONTAINER' is not running"
    local pid; pid="$(sread "$stage" pid)"
    pid_alive "$pid" && { echo "[jobctl] $stage is already running (pid $pid)"; return 0; }

    local out_dir; out_dir="$(sread "$stage" output_dir)"
    if [[ "$kind" == "trainer" ]]; then
        if [[ -n "$out_dir" ]]; then
            crun "rm -f ${out_dir}/PAUSE ${out_dir}/PAUSED" >/dev/null
            [[ -e "${REPO_ROOT}/${out_dir}/PAUSE" ]] \
                && die "could not clear ${out_dir}/PAUSE"
        fi
    else
        rm -f "$(sfile "$stage" paused)"
    fi
    local args
    if [[ $# -gt 0 ]]; then args="$(printf ' %q' "$@")"; printf '%s\n' "$args" > "$(sfile "$stage" args)"
    else args="$(sread "$stage" args)"; fi
    launch "$stage" "$kind" "$(sread "$stage" wandb_id)" "$args"
}

do_stop() {
    local stage="$1"
    local pid; pid="$(sread "$stage" pid)"
    if pid_alive "$pid"; then
        if in_container; then kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"
        else docker exec "$CONTAINER" bash -lc "kill -TERM -- -$pid 2>/dev/null || kill -TERM $pid"; fi
        echo "[jobctl] SIGTERM sent to $stage (pid $pid)"
    else
        echo "[jobctl] $stage is not running"
    fi
}

status_one() {
    local stage="$1"
    local sd; sd="$(state_dir "$stage")"
    [[ -d "$sd" ]] || return 0
    local kind pid out_dir state step started
    kind="$(stage_kind "$stage")"
    pid="$(sread "$stage" pid)"
    out_dir="$(sread "$stage" output_dir)"
    started="$(sread "$stage" started_at)"
    if pid_alive "$pid"; then state="RUNNING"; else state="stopped"; fi
    if [[ -n "$out_dir" && -e "${REPO_ROOT}/${out_dir}/PAUSE" ]]; then
        [[ "$state" == "RUNNING" ]] && state="RUNNING (pause requested)" || state="PAUSED"
    fi
    [[ -f "$(sfile "$stage" paused)" && "$state" == "stopped" ]] && state="PAUSED"
    step="$(newest_step "${REPO_ROOT}/${out_dir}")"
    printf '  %-10s %-26s pid=%-7s step=%-28s\n' "$stage" "$state" "${pid:-–}" "${step:-–}"
    printf '             kind=%-8s out=%s\n' "$kind" "${out_dir:-–}"
    [[ -n "$started" ]] && printf '             started=%s  exit_code=%s\n' "$started" "$(sread "$stage" exit_code)"
    if [[ -f "$sd/log" ]]; then
        printf '             last log: %s\n' "$(tail -1 "$sd/log" 2>/dev/null | cut -c1-100)"
    fi
}

do_status() {
    echo "[jobctl] container=${CONTAINER} ($(container_up && echo up || echo DOWN))"
    nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null \
        | sed 's/^/  GPU: /'
    local stage
    if [[ $# -gt 0 ]]; then
        status_one "$1"
    else
        for stage in $STAGES; do status_one "$stage"; done
    fi
}

do_logs() {
    local stage="$1" n="${2:-100}"
    local f; f="$(state_dir "$stage")/log"
    [[ -f "$f" ]] || die "no log for $stage yet ($f)"
    tail -n "$n" -f "$f"
}

# ----------------------------------------------------------------------- main
cmd="${1:-status}"; shift || true
case "$cmd" in
    start)  [[ $# -ge 1 ]] || usage; do_start "$@" ;;
    pause)  [[ $# -ge 1 ]] || usage; do_pause "$1" ;;
    resume) [[ $# -ge 1 ]] || usage; do_resume "$@" ;;
    stop)   [[ $# -ge 1 ]] || usage; do_stop "$1" ;;
    status) do_status "$@" ;;
    logs)   [[ $# -ge 1 ]] || usage; do_logs "$@" ;;
    *) usage ;;
esac
