#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

usage() {
  cat <<'HELP'
Usage: bash rknpu.sh build [--offline] | test | check [--ocr 48px] [--erase]
       bash rknpu.sh serve
       bash rknpu.sh run [--ocr 32px|48px|48px_ctc] [--erase] FILE...
FILE is relative to INPUT_DIR. See docker/rknpu/README.md for model profiles.
HELP
}

fail() { echo "RKNPU: $*" >&2; exit 1; }
action=${1:-help}
shift || true
export RKNPU_IMAGE=${RKNPU_IMAGE:-manga-rknpu:rock5b}
case "$action" in
  help|-h|--help) usage; exit ;;
  build)
    flags=()
    if [[ $# == 1 && $1 == --offline ]]; then
      flags=(--network none --build-arg PIP_NO_INDEX=1)
    elif (( $# )); then usage; exit 2; fi
    if [[ -n ${GITHUB_REPOSITORY:-} && -n ${GITHUB_SHA:-} ]]; then
      flags+=(--label "org.opencontainers.image.source=https://github.com/$GITHUB_REPOSITORY"
              --label "org.opencontainers.image.revision=$GITHUB_SHA")
    fi
    exec docker build "${flags[@]}" -t "$RKNPU_IMAGE" -f docker/rknpu/Dockerfile . ;;
  test)
    exec docker run --rm --pull=never --network none --entrypoint python \
      -v "$PWD/docker/rknpu/test_backend.py:/app/test_backend.py:ro" \
      -v "$PWD/docker/rknpu/test_jobs.py:/app/test_jobs.py:ro" \
      "$RKNPU_IMAGE" -m unittest -v test_backend test_jobs ;;
  check|run|serve) ;;
  *) usage; exit 2 ;;
esac

export MODEL_DIR=${MODEL_DIR:-"$PWD/models"}
export INPUT_DIR=${INPUT_DIR:-"$PWD/input"}
export OUTPUT_DIR=${OUTPUT_DIR:-"$PWD/output"}
export MANGA_RKNPU_CORE=${MANGA_RKNPU_CORE:-1}
case "$MANGA_RKNPU_CORE" in 1|2|4|7) ;; *) fail "Invalid core mask $MANGA_RKNPU_CORE" ;; esac

if [[ $action == serve && $# != 0 ]]; then fail "serve takes no arguments"; fi
ocr=48px
erase=()
images=()
while (( $# )); do
  case "$1" in
    --ocr) (( $# >= 2 )) || fail "Missing --ocr value"; ocr=$2; shift ;;
    --erase) erase=(--erase) ;;
    -*) fail "Unknown option $1" ;;
    *) images+=("$1") ;;
  esac
  shift
done

case "$ocr" in
  48px) name=ocr48; last=5; weights=(ocr_ar_48px.ckpt alphabet-all-v7.txt)
    profiles=(ocr48 ocr48_512x48 ocr48_1024x48) ;;
  32px) name=ocr32; last=2; weights=(ocr.ckpt alphabet-all-v5.txt)
    profiles=(ocr32 ocr32_512x32 ocr32_768x32) ;;
  48px_ctc) name=ctc; weights=(ocr-ctc.ckpt alphabet-all-v5.txt)
    profiles=(ctc_384x48 ctc_640x48 ctc_768x48 ctc_1152x48) ;;
  *) fail "Unknown OCR model $ocr" ;;
esac
if [[ $name != ctc && -f "$MODEL_DIR/rknpu/${name}kv.rknn" ]]; then
  profiles+=("${name}kv")
  for ((i=0; i<=last; i++)); do profiles+=("${name}d$i"); done
fi
if (( ${#erase[@]} )); then profiles+=(ctd aot); fi
if [[ $action == serve ]]; then profiles+=(aot); fi

if [[ -z ${RKNPU_DEVICE:-} ]]; then
  for driver in /sys/class/drm/card[0-9]*/device/driver; do
    [[ -L $driver && ${driver%/device/driver} != *-* ]] || continue
    [[ $(basename "$(readlink -f "$driver")") == [Rr][Kk][Nn][Pp][Uu] ]] || continue
    RKNPU_DEVICE="/dev/dri/$(basename "${driver%/device/driver}")"
    break
  done
fi
[[ -c ${RKNPU_DEVICE:-} ]] || fail "No RKNPU device. Check /sys/class/drm or set RKNPU_DEVICE."
export RKNPU_DEVICE
docker image inspect "$RKNPU_IMAGE" >/dev/null || fail "Run bash rknpu.sh build first."
missing=0
require_file() {
  if [[ ! -s $1 || ! -r $1 ]]; then echo "Missing or unreadable: $1" >&2; missing=1; fi
}
require_file "$MODEL_DIR/librknnrt.so"
for file in "${weights[@]}"; do require_file "$MODEL_DIR/ocr/$file"; done
for file in "${profiles[@]}"; do require_file "$MODEL_DIR/rknpu/$file.rknn"; done
if [[ ! -s "$MODEL_DIR/rknpu/default_2048x1536.rknn" && ! -s "$MODEL_DIR/rknpu/default_1536x2048.rknn" ]]; then
  echo "Missing Default detector profile in $MODEL_DIR/rknpu" >&2; missing=1
fi
args=()
for file in "${images[@]}"; do
  [[ $file != /* && /$file/ != */../* ]] || fail "Use a path relative to INPUT_DIR"
  require_file "$INPUT_DIR/$file"
  args+=("/input/$file")
done
(( missing == 0 )) || fail "See docker/rknpu/README.md for the model layout."
printf 'Device %s | mask %s | OCR %s | image %s\n' "$RKNPU_DEVICE" "$MANGA_RKNPU_CORE" "$ocr" "$RKNPU_IMAGE"
if [[ $action == serve ]]; then
  exec bash docker/rknpu/serve.sh
fi
if [[ $action == check ]]; then
  echo "Preflight passed. Detector canvas selection and inference are checked at runtime."
  exit
fi
(( ${#args[@]} )) || fail "Specify at least one image relative to INPUT_DIR"
exec bash docker/rknpu/run.sh --ocr "$ocr" "${erase[@]}" "${args[@]}"
