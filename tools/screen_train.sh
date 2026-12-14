#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEVICE=${DEVICE:-cuda}
MAX_START_USED_MIB=${MAX_START_USED_MIB:-4096}
MAX_YOLO_USED_MIB=${MAX_YOLO_USED_MIB:-24576}
MAX_CRNN_USED_MIB=${MAX_CRNN_USED_MIB:-28672}
CONDA_ENV=${CONDA_ENV:-gauge-reader}
CONDA_SH=${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}

usage() {
    printf 'Usage: bash tools/screen_train.sh [--device cuda] [--dry-run]\n'
    printf 'Internal: --worker yolo|crnn --run-dir PATH --device NAME\n'
}


dataset_tasks() {
    case "$1" in
        gauge|round_hygro|circular_hygro) printf '%s\n' region obb pose text crnn ;;
        digital|digital_indicator) printf '%s\n' screen crnn unit ;;
        thermo) printf '%s\n' thermo_pose range ;;
        *) printf 'Unknown dataset: %s\n' "$1" >&2; return 1 ;;
    esac
}


training_parameters() {
    case "$1" in
        obb|pose) printf '300 8\n' ;;
        crnn) printf '500 16\n' ;;
        *) printf '200 8\n' ;;
    esac
}


job_list() {
    local lane=$1 mode task
    if [[ $lane == yolo ]]; then
        printf '%s\n' global:detect global:router
    fi
    for mode in gauge digital thermo round_hygro circular_hygro digital_indicator; do
        while read -r task; do
            if { [[ $lane == crnn ]] && [[ $task == crnn ]]; } || { [[ $lane == yolo ]] && [[ $task != crnn ]]; }; then
                printf '%s:%s\n' "$mode" "$task"
            fi
        done < <(dataset_tasks "$mode")
    done
}


job_command() {
    local mode=$1 task=$2 epochs=$3 batch=$4 device=$5
    if [[ $mode == global ]]; then
        printf 'python -u main.py train --task %q --device %q --epochs %q --batch %q' \
            "$task" "$device" "$epochs" "$batch"
    else
        printf 'python -u main.py train --dataset %q --task %q --device %q --epochs %q --batch %q' \
            "$mode" "$task" "$device" "$epochs" "$batch"
    fi
}


wait_for_memory() {
    local limit=$1 used
    while true; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)
        [[ $used -le $limit ]] && return 0
        printf 'Waiting for GPU memory: used=%s MiB limit=%s MiB\n' "$used" "$limit"
        sleep 30
    done
}


run_worker() {
    local lane=$1 run_dir=$2 device=$3 entry mode task epochs batch name log command limit
    local failed=0
    mkdir -p "$run_dir"
    cd "$ROOT"
    while read -r entry; do
        mode=${entry%%:*}
        task=${entry##*:}
        read -r epochs batch <<< "$(training_parameters "$task")"
        name="${mode}-${task}"
        log="$run_dir/$name.log"
        if [[ -f "$run_dir/$name.done" ]]; then
            printf '%s\t%s\t%s\t%s\n' "$mode" "$task" skipped "$log" >> "$run_dir/status.tsv"
            continue
        fi
        limit=$MAX_YOLO_USED_MIB
        [[ $lane == crnn ]] && limit=$MAX_CRNN_USED_MIB
        wait_for_memory "$limit"
        command=$(job_command "$mode" "$task" "$epochs" "$batch" "$device")
        printf '%s\n' "$command" > "$run_dir/$name.command"
        printf '%s\t%s\t%s\t%s\n' "$mode" "$task" running "$log" >> "$run_dir/status.tsv"
        printf '[%s] START %s epochs=%s batch=%s device=%s\n' "$(date -Is)" "$name" "$epochs" "$batch" "$device" >> "$log"
        if eval "$command" >> "$log" 2>&1; then
            printf '[%s] DONE %s\n' "$(date -Is)" "$name" >> "$log"
            touch "$run_dir/$name.done"
            rm -f "$run_dir/$name.failed"
            printf '%s\t%s\t%s\t%s\n' "$mode" "$task" done "$log" >> "$run_dir/status.tsv"
        else
            code=$?
            failed=$((failed + 1))
            printf '[%s] FAILED %s exit=%s\n' "$(date -Is)" "$name" "$code" >> "$log"
            touch "$run_dir/$name.failed"
            printf '%s\t%s\t%s\t%s\n' "$mode" "$task" "failed:$code" "$log" >> "$run_dir/status.tsv"
        fi
    done < <(job_list "$lane")
    [[ $failed -eq 0 ]]
}


wait_for_current_training() {
    while true; do
        if ! ps -eo comm,args | awk '$1 ~ /^python/ && $0 ~ /main[.]py train/ {found=1} END {exit !found}'; then
            return 0
        fi
        printf 'Waiting for the existing training process to finish\n'
        sleep 30
    done
}


main() {
    local device=$DEVICE dry_run=0 worker='' run_dir=''
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --device) device=$2; shift 2 ;;
            --dry-run) dry_run=1; shift ;;
            --worker) worker=$2; shift 2 ;;
            --run-dir) run_dir=$2; shift 2 ;;
            -h|--help) usage; return 0 ;;
            *) usage >&2; return 2 ;;
        esac
    done
    if [[ $dry_run -eq 1 ]]; then
        local entry mode task epochs batch
        while read -r entry; do
            mode=${entry%%:*}
            task=${entry##*:}
            read -r epochs batch <<< "$(training_parameters "$task")"
            job_command "$mode" "$task" "$epochs" "$batch" "$device"
            printf '\n'
        done < <(job_list yolo; job_list crnn)
        return 0
    fi
    if [[ -n $worker ]]; then
        [[ $worker == yolo || $worker == crnn ]] || { printf 'Invalid worker: %s\n' "$worker" >&2; return 2; }
        [[ -n $run_dir ]] || { printf '--run-dir is required with --worker\n' >&2; return 2; }
        if [[ -f $CONDA_SH ]]; then
            source "$CONDA_SH"
            conda activate "$CONDA_ENV"
        fi
        export PYTHONIOENCODING=utf-8
        run_worker "$worker" "$run_dir" "$device"
        return 0
    fi
    command -v screen >/dev/null || { printf 'screen is not installed\n' >&2; return 1; }
    command -v nvidia-smi >/dev/null || { printf 'nvidia-smi is required for GPU memory guards\n' >&2; return 1; }
    wait_for_current_training
    while true; do
        local used
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)
        [[ $used -le $MAX_START_USED_MIB ]] && break
        printf 'Waiting before launch: used=%s MiB limit=%s MiB\n' "$used" "$MAX_START_USED_MIB"
        sleep 30
    done
    local stamp session_root
    stamp=$(date +%Y%m%d-%H%M%S)
    run_dir=${SCREEN_TRAIN_ROOT:-"$ROOT/outputs/train/screen/$stamp"}
    mkdir -p "$run_dir"
    printf 'dataset\ttask\tstate\tlog\n' > "$run_dir/status.tsv"
    printf 'device=%s\nstarted=%s\n' "$device" "$(date -Is)" > "$run_dir/config.txt"
    for worker in yolo crnn; do
        session_root="gauge-$worker-$stamp"
        screen -dmS "$session_root" bash -lc "bash $(printf '%q' "$ROOT/tools/screen_train.sh") --worker $worker --run-dir $(printf '%q' "$run_dir") --device $(printf '%q' "$device")"
        printf 'Started screen session %s for %s queue\n' "$session_root" "$worker"
    done
    printf 'Status: %s\n' "$run_dir/status.tsv"
}


main "$@"
