#!/usr/bin/env bash
# Build the synthetic gauge dataset — the ONLY supported entry point.
#
#   bash build_dataset.sh --count 200
#
# It pulls the Blender image if needed, renders inside the container, shows a live
# progress bar and validates the result. Docker and WSLc are both supported
# (engine auto-detected; override with --engine docker|wslc).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$SCRIPT_DIR"
cd "$REPO"

# Keep MSYS from rewriting mount paths / --entrypoint arguments.
export MSYS2_ARG_CONV_EXCL='*'

IMAGE="${SYNTH_IMAGE:-docker.m.daocloud.io/linuxserver/blender:4.1.1}"
ENGINE="${SYNTH_ENGINE:-auto}"
CONFIG="configs/synth/synth.json"
OUT=""
COUNT=""
START=""
VARIANT="main"
GIT_COMMIT=""
DO_VALIDATE=1

usage() {
  cat <<'EOF'
Usage: bash build_dataset.sh [options]

  --count N          number of scenes to render (default: from config)
  --start N          first seed (default: from config)
  --out DIR          output directory (default: from config, usually dataset/synth)
  --variant NAME     main (default) or decimal
  --config FILE      generation config (default: configs/synth/synth.json)
  --engine ENGINE    auto (default), wslc or docker
  --image IMAGE      Blender image (default: docker.m.daocloud.io/linuxserver/blender:4.1.1)
  --git-commit SHA   commit recorded in annotations (default: current HEAD)
  --no-validate      skip dataset validation
  -h, --help         show this help

Environment: SYNTH_IMAGE, SYNTH_ENGINE, REPO_WIN (Windows mount path), PYTHON.

Only images, annotations, manifest, progress, stats, render.log and the validation
report are written; images are gitignored.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --count) COUNT="$2"; shift 2 ;;
    --start) START="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --variant) VARIANT="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --engine) ENGINE="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --git-commit) GIT_COMMIT="$2"; shift 2 ;;
    --no-validate) DO_VALIDATE=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

log()  { printf '[build-dataset] %s\n' "$*"; }
die()  { printf '[build-dataset][error] %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- prerequisites
find_python() {
  local candidate
  if [[ -n "${PYTHON:-}" ]] && "$PYTHON" -c 'import sys' >/dev/null 2>&1; then
    printf '%s' "$PYTHON"; return 0
  fi
  for candidate in python3 python py \
    "/c/Users/WilliamWu/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/python.exe"; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys' >/dev/null 2>&1; then
      printf '%s' "$candidate"; return 0
    fi
  done
  return 1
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

if [[ "$ENGINE" == "auto" ]]; then
  if ENGINE="$(find_engine wslc)"; then
    :
  elif ENGINE="$(find_engine docker)"; then
    :
  else
    die "neither 'wslc' nor 'docker' found (PATH + common install dirs). Install one, or pass --engine '/c/Program Files/WSL/wslc'"
  fi
else
  ENGINE="$(find_engine "$ENGINE")" || die "engine '$ENGINE' not found (PATH + common install dirs)"
fi

PY="$(find_python || true)"

# Resolve the host path mounted at /work. WSLc needs the Windows form (E:\...);
# Docker Desktop accepts it too, and Linux/macOS use $PWD.
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) MOUNT="${REPO_WIN:-$(pwd -W)}" ;;
  *)                    MOUNT="${REPO_WIN:-$REPO}" ;;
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

CONFIG_WORK="$(to_work "$CONFIG")"

# Default output dir comes from the config so it always matches what the generator writes.
if [[ -z "$OUT" && -n "$PY" ]]; then
  OUT="$("$PY" - "$CONFIG" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1], encoding="utf-8")).get("output", "dataset/synth"))
except Exception:
    print("dataset/synth")
PY
)"
fi
OUT="${OUT:-dataset/synth}"
OUT_WORK="$(to_work "$OUT")"

COMMIT="${GIT_COMMIT:-$(git rev-parse --short HEAD 2>/dev/null || true)}"
COMMIT="${COMMIT:-unknown}"
mkdir -p "$OUT"
LOG_FILE="$OUT/render.log"
: > "$LOG_FILE"
rm -f "$OUT/progress.json"

[[ -f "$REPO/references/SyncG/blender_project/fakemeter_oil_new.blend" ]] \
  || die "missing Blender scene: references/SyncG/blender_project/fakemeter_oil_new.blend"

# ------------------------------------------------------------------- container
if ! "$ENGINE" image inspect "$IMAGE" >/dev/null 2>&1; then
  log "image not found locally, pulling $IMAGE"
  "$ENGINE" pull "$IMAGE" || die "failed to pull $IMAGE (check the mirror/network)"
fi

log "engine=$ENGINE image=$IMAGE"
log "config=$CONFIG out=$OUT variant=$VARIANT commit=$COMMIT"
[[ -n "$COUNT" ]] && log "count=$COUNT start=${START:-auto}"

CONTAINER="synth-render-$$"
RUN_ARGS=( run --rm --name "$CONTAINER" -v "${MOUNT}:/work"
           --entrypoint /usr/bin/blender "$IMAGE"
           -b /work/references/SyncG/blender_project/fakemeter_oil_new.blend
           -noaudio --python-exit-code 1
           -P /work/gauge/synth/_blender_entry.py --
           --config "$CONFIG_WORK" --out "$OUT_WORK" --variant "$VARIANT"
           --git-commit "$COMMIT" )
if [[ -n "$COUNT" ]]; then RUN_ARGS+=( --count "$COUNT" ); fi
if [[ -n "$START" ]]; then RUN_ARGS+=( --start "$START" ); fi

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
  "$ENGINE" rm -f "$CONTAINER" >/dev/null 2>&1 || true
}
trap cleanup INT TERM

log "rendering ... (log: $LOG_FILE)"
"$ENGINE" "${RUN_ARGS[@]}" >"$LOG_FILE" 2>&1 &
RENDER_PID=$!

while kill -0 "$RENDER_PID" 2>/dev/null; do
  draw_progress "$OUT/progress.json"
  sleep 1
done
wait "$RENDER_PID"; RC=$?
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

# ------------------------------------------------------------------ validation
if [[ "$DO_VALIDATE" == 1 ]]; then
  [[ -n "$PY" ]] || die "no Python interpreter found for validation (set PYTHON=...)"
  log "validating"
  REPO_HOST="$(pwd -W 2>/dev/null || pwd)"
  OUT_HOST="$(cd "$OUT" && { pwd -W 2>/dev/null || pwd; })"
  if ! "$PY" "$REPO_HOST/gauge/synth/validate.py" --dataset "$OUT_HOST" \
        --report "$OUT_HOST/validation_report.json"; then
    die "dataset validation failed; see $OUT/validation_report.json"
  fi
fi

log "done. images: $OUT/images, annotations: $OUT/annotations, manifest: $OUT/manifest.jsonl"
