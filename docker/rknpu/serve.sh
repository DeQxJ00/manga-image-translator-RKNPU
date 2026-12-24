#!/usr/bin/env bash
set -euo pipefail
device=${RKNPU_DEVICE:?Start the service with bash rknpu.sh serve}
port=${RKNPU_PORT:-8765}
settings_dir=${RKNPU_SETTINGS_DIR:-"$(realpath "$MODEL_DIR")-settings"}
mkdir -p -m 700 "$settings_dir"
env_args=(--mount "type=bind,source=$(realpath "$settings_dir"),target=/config")
samples=${RKNPU_SAMPLE_DIR:-"$(realpath "$MODEL_DIR")/../benchmark-samples"}
if [[ -d "$samples" ]]; then
  for page in 00 08 18 22 30; do
    if [[ -f "$samples/$page.jpg" && ! -L "$samples/$page.jpg" ]]; then
      env_args+=(--mount "type=bind,source=$(realpath "$samples/$page.jpg"),target=/samples/$page.jpg,readonly")
    fi
  done
fi
if [[ -n ${RKNPU_TRANSLATOR_ENV:-} ]]; then
  env_args+=(--env-file "$RKNPU_TRANSLATOR_ENV")
fi
exec docker run "${env_args[@]}" -d --name manga-rknpu --pull=never --restart unless-stopped \
  -e RKNPU_LAMA_CORES="${RKNPU_LAMA_CORES:-3}" -e MANGA_RKNPU_SERVER=1 --tmpfs /app/result:size=512m,mode=1777 --read-only --tmpfs /tmp:size=384m,mode=1777 --memory=5g \
  --user "$(id -u):$(id -g)" --group-add "$(stat -c %g "$device")" \
  -e YOUDAO_APP_KEY -e YOUDAO_SECRET_KEY -e BAIDU_APP_ID -e BAIDU_SECRET_KEY \
  --device "$device" --cap-drop ALL --security-opt no-new-privileges \
  --mount "type=bind,source=$(realpath "$MODEL_DIR"),target=/app/models,readonly" \
  -p "127.0.0.1:$port:8765" -e MANGA_RKNPU_CORE="${MANGA_RKNPU_CORE:-1}" \
  --health-cmd "python -c 'import urllib.request; urllib.request.urlopen(\"http://127.0.0.1:8765/\", timeout=5)'" \
  --health-start-period=20s --health-interval=30s --health-timeout=8s \
  "${RKNPU_IMAGE:-manga-rknpu:rock5b}" serve
