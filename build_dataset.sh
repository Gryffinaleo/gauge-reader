#!/usr/bin/env bash
# Build the synthetic gauge dataset — the ONLY supported entry point.
#
#   bash build_dataset.sh --count 200
#   bash build_dataset.sh --count 200 --engine blender     # no container needed
#
# Rendering runs in Blender either inside a container (Docker or WSLc, engine
# auto-detected) or through a locally installed Blender in background/headless
# mode. The script shows a live progress bar and validates the result.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$SCRIPT_DIR"
cd "$REPO"

# Keep MSYS from rewriting mount paths / --entrypoint arguments.
export MSYS2_ARG_CONV_EXCL='*'

IMAGE="${SYNTH_IMAGE:-docker.m.daocloud.io/linuxserver/blender:4.1.1}"
ENGINE="${SYNTH_ENGINE:-auto}"
BLENDER_BIN="${SYNTH_BLENDER:-}"
CONFIG="configs/synth.json"
OUT=""
COUNT=""
START=""
VARIANT="main"
MODE=""
ENTRY="gauge/synth/_blender_entry.py"
BASE_SCENE="dataset/blender_project/pointer-gauge.blend"
DEVICE=""
GIT_COMMIT=""
DO_VALIDATE=1

usage() {
  cat <<'EOF'
Usage: bash build_dataset.sh [options]

  --count N          number of scenes to render (default: config 'count')
  --start N          first seed (default: config 'start_seed')
  --out DIR          output override (default: per-mode path from config,
                     e.g. dataset/synth-gauge)
  --variant NAME     main (default) or decimal
  --mode NAME        gauge (pressure only), digital, thermometer or multi (random 1-3 types);
                     omit to keep the legacy synthetic pipeline
  --device DEVICE    Cycles device: auto (default), cpu, cuda or optix
  --config FILE      generation config (default: configs/synth.json, or
                     configs/synth_assets.json when --mode is set)
  --engine ENGINE    auto (default), wslc, docker or blender (headless, no container)
  --blender PATH     local Blender executable (implies --engine blender)
  --image IMAGE      Blender image (default: docker.m.daocloud.io/linuxserver/blender:4.1.1)
                     (container engines only)
  --git-commit SHA   commit recorded in annotations (default: current HEAD)
  --python PATH      host Python with cv2/pyyaml/numpy/tqdm (default: auto-detect)
  --no-validate      skip dataset validation
  -h, --help         show this help

Environment: SYNTH_IMAGE, SYNTH_ENGINE, SYNTH_BLENDER, REPO_WIN, PYTHON.

Only images, annotations, manifest, progress, stats, render.log and the validation
report are written under the output directory; images are gitignored. Each mode
defaults to its own directory (dataset/synth-<mode>), so different modes can
coexist; rerunning the same command resumes from existing complete scenes.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --count) COUNT="$2"; shift 2 ;;
    --start) START="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --variant) VARIANT="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --engine) ENGINE="$2"; shift 2 ;;
    --blender) BLENDER_BIN="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --git-commit) GIT_COMMIT="$2"; shift 2 ;;
    --python) PYTHON_OPT="$2"; shift 2 ;;
    --no-validate) DO_VALIDATE=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

log()  { printf '[build-dataset] %s\n' "$*"; }
die()  { printf '[build-dataset][error] %s\n' "$*" >&2; exit 1; }

case "$DEVICE" in
  ""|auto|cpu|cuda|optix) ;;
  *) die "unknown device: $DEVICE (auto, cpu, cuda, optix)" ;;
esac

case "$MODE" in
  "") ;;
  gauge|digital|thermometer|multi) ;;
  *) die "unknown mode: $MODE (gauge, digital, thermometer, multi)" ;;
esac

if [[ -n "$MODE" ]]; then
  ENTRY="gauge/synth_assets/_blender_entry.py"
  if [[ "$CONFIG" == "configs/synth.json" ]]; then
    CONFIG="configs/synth_assets.json"
  fi
fi

# ---------------------------------------------------------------- prerequisites
# The host Python runs the asset-preparation and photo-degradation stages, so it
# must have the project's data dependencies (not just be importable).
HOST_PY_DEPS='import cv2, yaml, numpy, tqdm'

host_python_ok() {
  "$1" -c "$HOST_PY_DEPS" >/dev/null 2>&1
}

find_python() {
  local candidate
  if [[ -n "${PYTHON_OPT:-}" ]]; then
    if ! command -v "$PYTHON_OPT" >/dev/null 2>&1 && [[ ! -x "$PYTHON_OPT" ]]; then
      die "--python '$PYTHON_OPT' is not executable"
    fi
    host_python_ok "$PYTHON_OPT" \
      || die "--python '$PYTHON_OPT' is missing host dependencies (cv2/pyyaml/numpy/tqdm)"
    printf '%s' "$PYTHON_OPT"
    return 0
  fi
  if [[ -n "${PYTHON:-}" ]]; then
    host_python_ok "$PYTHON" \
      || die "PYTHON='$PYTHON' is missing host dependencies (cv2/pyyaml/numpy/tqdm); activate the gauge-reader environment or pass --python"
    printf '%s' "$PYTHON"
    return 0
  fi
  # Prefer the activated conda environment, then "python". "python3" may resolve
  # to a different interpreter without opencv in Git Bash/UCRT64.
  local candidates=(python python3 py)
  if [[ -n "${CONDA_PREFIX:-}" ]]; then
    candidates=("$CONDA_PREFIX/python.exe" "$CONDA_PREFIX/python" "${candidates[@]}")
  fi
  for env in "$HOME"/miniconda3/envs/* "$HOME"/anaconda3/envs/* /d/miniconda3/envs/*; do
    if [[ -x "$env/python.exe" ]]; then
      candidates+=("$env/python.exe")
    fi
  done
  candidates+=("/c/Users/WilliamWu/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/python.exe")
  for candidate in "${candidates[@]}"; do
    if [[ "$candidate" == /* ]]; then
      [[ -x "$candidate" ]] || continue
    else
      command -v "$candidate" >/dev/null 2>&1 || continue
    fi
    if host_python_ok "$candidate"; then
      printf '%s' "$candidate"
      return 0
    fi
  done
  die "no Python with cv2/pyyaml/numpy/tqdm found; activate the project environment or pass --python /path/to/python"
}

# Resolve an engine by name, then by common install locations. Windows terminals
# do not always export WSL/Docker to the Git-Bash PATH, so "command -v" alone is
# not reliable here.
find_engine() {
  local name="$1" candidate
  command -v "$name" >/dev/null 2>&1 && { printf '%s' "$name"; return 0; }
  command -v "$name.exe" >/dev/null 2>&1 && { printf '%s' "$name.exe"; return 0; }
  for candidate in \
    "/c/Program Files/WSL/$name" \
    "/c/Program Files/WSL/$name.exe" \
    "/mnt/c/Program Files/WSL/$name.exe" \
    "/c/Program Files/Docker/Docker/resources/bin/$name" \
    "/c/Program Files/Docker/Docker/resources/bin/$name.exe" \
    "/mnt/c/Program Files/Docker/Docker/resources/bin/$name.exe" \
    "/usr/bin/$name" \
    "/usr/local/bin/$name"; do
    if [[ -x "$candidate" ]]; then
      printf '%s' "$candidate"
      return 0
    fi
  done
  return 1
}

# Local Blender for headless rendering: PATH first, then the usual install dirs.
# Blender >= 4.1 is expected (same as the container image).
find_blender() {
  local name candidate
  for name in blender blender.exe; do
    command -v "$name" >/dev/null 2>&1 && { printf '%s' "$(command -v "$name")"; return 0; }
  done
  for candidate in \
    "/c/Program Files/Blender Foundation"/*/blender.exe \
    "/mnt/c/Program Files/Blender Foundation"/*/blender.exe \
    "${LOCALAPPDATA:-/nonexistent}/Programs/Blender Foundation"/*/blender.exe \
    /usr/bin/blender \
    /usr/local/bin/blender \
    /snap/bin/blender \
    /opt/blender/blender \
    /Applications/Blender.app/Contents/MacOS/Blender; do
    if [[ -x "$candidate" ]]; then
      printf '%s' "$candidate"
      return 0
    fi
  done
  return 1
}

CONTAINER_MODE=1
if [[ -n "$BLENDER_BIN" ]]; then
  [[ -x "$BLENDER_BIN" ]] || die "Blender not executable: $BLENDER_BIN"
  ENGINE="blender"
else
  case "$ENGINE" in
    auto)
      if ENGINE="$(find_engine wslc)"; then
        :
      elif ENGINE="$(find_engine docker)"; then
        :
      elif BLENDER_BIN="$(find_blender)"; then
        ENGINE="blender"
      else
        die "no render backend: neither wslc/docker nor a local Blender was found. Install one, or pass --engine '/c/Program Files/WSL/wslc' or --blender /path/to/blender"
      fi
      ;;
    blender)
      BLENDER_BIN="$(find_blender)" \
        || die "Blender not found (PATH + common install dirs); pass --blender /path/to/blender or set SYNTH_BLENDER"
      ENGINE="blender"
      ;;
    docker|wslc)
      ENGINE="$(find_engine "$ENGINE")" || die "engine '$ENGINE' not found (PATH + common install dirs)"
      ;;
    *)
      die "unknown engine: $ENGINE (auto, wslc, docker, blender)"
      ;;
  esac
fi
if [[ "$ENGINE" == "blender" ]]; then
  CONTAINER_MODE=0
fi

PY="$(find_python)"
log "host python: $PY"

# Resolve the host path mounted at /work. WSLc needs the Windows form (E:\...);
# Docker Desktop accepts it too, and Linux/macOS use $PWD.
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    if [[ -n "${REPO_WIN:-}" ]]; then
      MOUNT="$REPO_WIN"
    elif command -v cygpath >/dev/null 2>&1; then
      MOUNT="$(cygpath -w "$REPO")"
    else
      MOUNT="$REPO"
    fi
    ;;
  *) MOUNT="${REPO_WIN:-$REPO}" ;;
esac

to_work() {
  # repo-relative paths are mounted under /work; absolute paths under the repo are stripped
  local path="$1"
  if command -v cygpath >/dev/null 2>&1; then
    case "$path" in
      [A-Za-z]:[\\/]*) path="$(cygpath -u "$path")" ;;
    esac
  fi
  case "$path" in
    "$REPO"/*) printf '/work/%s' "${path#"$REPO"/}" ;;
    /work/*)   printf '%s' "$path" ;;
    /*)        die "path outside the repository cannot be mounted: $path" ;;
    *)         printf '/work/%s' "$path" ;;
  esac
}

to_native() {
  # Blender runs as a native process: relative paths pass through, MSYS absolute
  # paths are converted to the Windows form.
  local path="$1"
  case "$path" in
    /*)
      if command -v cygpath >/dev/null 2>&1; then
        cygpath -w "$path"
      else
        printf '%s' "$path"
      fi
      ;;
    *) printf '%s' "$path" ;;
  esac
}

# Default output comes from the config so it always matches what the generator writes.
if [[ -z "$OUT" && -n "$PY" ]]; then
  OUT="$("$PY" - "$CONFIG" "$MODE" <<'PY'
import json
import sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
mode = sys.argv[2]
if mode:
    outputs = data.get("mode_outputs") or {}
    print(outputs.get(mode) or Path(data.get("output", "dataset/synth")) / mode)
else:
    print(data.get("output", "dataset/synth"))
PY
)"
fi
if [[ -z "$OUT" && -n "$MODE" ]]; then
  OUT="dataset/synth-$MODE"
fi
OUT="${OUT:-dataset/synth}"

COMMIT="${GIT_COMMIT:-$(git rev-parse --short HEAD 2>/dev/null || true)}"
COMMIT="${COMMIT:-unknown}"
mkdir -p "$OUT"
LOG_FILE="$OUT/render.log"
: > "$LOG_FILE"
rm -f "$OUT/progress.json"

[[ -f "$REPO/$BASE_SCENE" ]] \
  || die "missing Blender scene: $BASE_SCENE"

# Host-side asset preparation (cleaned dial textures) is needed only when a
# pressure dial is rendered; pure digital/thermometer scenes skip it.
if [[ "$MODE" == "digital" || "$MODE" == "thermometer" ]]; then
  log "asset preparation skipped for mode=$MODE"
elif [[ -n "$PY" ]]; then
  log "preparing synthetic assets"
  "$PY" main.py synth-assets || die "failed to prepare synthetic assets"
else
  log "warning: no Python found; cleaned dial textures skipped"
fi

# --------------------------------------------------------------- render backend
CONTAINER=""
CMD=()
if [[ "$CONTAINER_MODE" == 1 ]]; then
  if ! "$ENGINE" image inspect "$IMAGE" >/dev/null 2>&1; then
    log "image not found locally, pulling $IMAGE"
    "$ENGINE" pull "$IMAGE" || die "failed to pull $IMAGE (check the mirror/network)"
  fi
  log "engine=$ENGINE image=$IMAGE"
  CONTAINER="synth-render-$$"
  CONFIG_WORK="$(to_work "$CONFIG")"
  OUT_WORK="$(to_work "$OUT")"
  GPU_ARGS=()
  if [[ "$DEVICE" =~ ^(cuda|optix)$ ]] && [[ "$(basename "$ENGINE")" == docker* ]]; then
    GPU_ARGS=( --gpus all )
    log "docker GPU requested, passing --gpus all (needs nvidia-container-toolkit)"
  fi
  CMD=( "$ENGINE" run --rm --name "$CONTAINER" "${GPU_ARGS[@]}" -v "${MOUNT}:/work"
        --entrypoint /usr/bin/blender "$IMAGE"
        -b "/work/$BASE_SCENE"
        -noaudio --python-exit-code 1
        -P "/work/$ENTRY" --
        --config "$CONFIG_WORK" --out "$OUT_WORK" --variant "$VARIANT"
        --git-commit "$COMMIT" )
else
  log "engine=blender (headless) blender=$BLENDER_BIN"
  CMD=( "$BLENDER_BIN"
        -b "$BASE_SCENE"
        -noaudio --python-exit-code 1
        -P "$ENTRY" --
        --config "$(to_native "$CONFIG")" --out "$(to_native "$OUT")" --variant "$VARIANT"
        --git-commit "$COMMIT" )
fi
log "config=$CONFIG entry=$ENTRY out=$OUT mode=${MODE:-legacy} variant=$VARIANT device=${DEVICE:-auto} commit=$COMMIT"
[[ -n "$COUNT" ]] && log "count=$COUNT start=${START:-auto}"
if [[ -n "$DEVICE" ]]; then CMD+=( --device "$DEVICE" ); fi
if [[ -n "$COUNT" ]]; then CMD+=( --count "$COUNT" ); fi
if [[ -n "$START" ]]; then CMD+=( --start "$START" ); fi
if [[ -n "$MODE" ]]; then CMD+=( --mode "$MODE" ); fi

LAST_LINE=""
draw_progress() {
  local progress="$1"
  [[ -f "$progress" ]] || return 0
  [[ -n "$PY" ]] || return 0
  local line
  line="$("$PY" - "$progress" <<'PY' 2>/dev/null || true
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    raise SystemExit(0)
width = 28
filled = int(width * data.get("percent", 0.0) / 100.0)
bar = "#" * filled + "-" * (width - filled)
state = data.get("status", "rendering")
sys.stdout.write(
    f"[{bar}] {data.get('done', 0)}/{data.get('total', 0)} "
    f"{data.get('percent', 0.0):5.1f}% elapsed {data.get('elapsed_s', 0.0):>7.1f}s "
    f"eta {data.get('eta_s', 0.0):>7.1f}s {state}"
)
PY
)"
  if [[ -n "$line" && "$line" != "$LAST_LINE" ]]; then
    printf '\r%s' "$line"
    LAST_LINE="$line"
  fi
}

cleanup() {
  [[ -n "${RENDER_PID:-}" ]] && kill "$RENDER_PID" 2>/dev/null || true
  if [[ -n "${CONTAINER:-}" ]]; then
    "$ENGINE" rm -f "$CONTAINER" >/dev/null 2>&1 || true
  fi
}
trap cleanup INT TERM

log "rendering ... (log: $LOG_FILE)"
"${CMD[@]}" >"$LOG_FILE" 2>&1 &
RENDER_PID=$!

while kill -0 "$RENDER_PID" 2>/dev/null; do
  draw_progress "$OUT/progress.json"
  sleep 1
done
RC=0
wait "$RENDER_PID" || RC=$?
RENDER_PID=""
trap - INT TERM

draw_progress "$OUT/progress.json"
echo ""

if [[ "$RC" -ne 0 ]]; then
  log "render failed with exit code $RC; tail of $LOG_FILE:"
  tail -30 "$LOG_FILE" || true
  exit "$RC"
fi

IMAGES=$(find "$OUT/images" -maxdepth 1 -name '*.jpg' 2>/dev/null | wc -l | tr -d ' ')
log "rendered $IMAGES image(s) -> $OUT"
REPO_HOST="$(pwd -W 2>/dev/null || pwd)"
OUT_HOST="$(cd "$OUT" && { pwd -W 2>/dev/null || pwd; })"

# ------------------------------------------------------------------ degradation
if [[ -n "$PY" ]]; then
  log "applying photometric degradation"
  "$PY" main.py degrade-synth --dataset "$OUT_HOST" --config "$CONFIG" \
    || die "photometric degradation failed"
else
  log "warning: no Python found; imaging degradation skipped"
fi

# ------------------------------------------------------------------ validation
if [[ "$DO_VALIDATE" == 1 ]]; then
  [[ -n "$PY" ]] || die "no Python interpreter found for validation (set PYTHON=...)"
  log "validating"
  if ! "$PY" "$REPO_HOST/gauge/synth/validate.py" --dataset "$OUT_HOST" \
        --report "$OUT_HOST/validation_report.json"; then
    die "dataset validation failed; see $OUT/validation_report.json"
  fi
fi

log "done. images: $OUT/images, annotations: $OUT/annotations, manifest: $OUT/manifest.jsonl"
