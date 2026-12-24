#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_DIR:?Set MODEL_DIR to the host directory containing ocr/, rknpu/ and librknnrt.so}"
: "${INPUT_DIR:?Set INPUT_DIR to the folder with input images}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the result directory}"
device=${RKNPU_DEVICE:-/dev/dri/card1}
test -c "$device"
test -f "$MODEL_DIR/librknnrt.so"
test -d "$INPUT_DIR"
mkdir -p "$OUTPUT_DIR"
exec docker run --pull=never --rm --network none --read-only --tmpfs /tmp \
  --user "$(id -u):$(id -g)" --group-add "$(stat -c %g "$device")" \
  --device "$device" --cap-drop ALL --security-opt no-new-privileges --memory=5g \
  --mount "type=bind,source=$(realpath "$MODEL_DIR"),target=/app/models,readonly" \
  --mount "type=bind,source=$(realpath "$INPUT_DIR"),target=/input,readonly" \
  --mount "type=bind,source=$(realpath "$OUTPUT_DIR"),target=/output" \
  -e MANGA_RKNPU_CORE="${MANGA_RKNPU_CORE:-1}" \
  "${RKNPU_IMAGE:-manga-rknpu:rock5b}" "$@"
