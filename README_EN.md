# Manga Image Translator · RKNPU

[中文](README.md) · [Model inventory](docker/rknpu/README.md#模型布局) · [Upstream application](README_UPSTREAM.md)

**Tested on a Radxa ROCK 5B (Rockchip RK3588) running ARM64 Linux and Docker.** Other boards and SoCs have not been verified.

This fork runs manga text detection, recognition and optional text removal on the Rock 5B (RK3588) using ARM64 Docker. Run `bash rknpu.sh serve` for the [Web UI and HTTP API](docker/rknpu/WEB.md). The service binds to 127.0.0.1:8765. The upstream UI and translation API default to re-rendering the original text. Configure a custom OpenAI-compatible endpoint, Youdao or Baidu with your own credentials.

## Suwayomi

Open `/settings/api` for settings, `/suwayomi/docs` for Swagger UI and `/suwayomi/openapi.json` for the OpenAPI schema. Single-page clients must migrate from `/translate` to `/translate/single`. Use `/translate/batch` for chapters and `/upscale` for image enlargement. Submit asynchronous requests to `/translate/jobs/single` or `/translate/jobs/batch` and track them at `/settings/jobs`.

## Docker Compose

Place [compose.rknpu.yaml](compose.rknpu.yaml) beside `models/`, `models-settings/`, `result/` and `benchmark-samples/`. Create these directories as the service user. Put the ARM64 runtime at `models/librknnrt.so`, OCR checkpoints and alphabets in `models/ocr/` and RKNN files in `models/rknpu/`. Set `MODEL_DIR` in `.env` to use an existing directory. See the [model tree and device setup](README.md#docker-compose-启动-web-和-api).

The defaults assume UID/GID 1000, device `/dev/dri/card1` and device group 44. Verify these first. Run `docker compose -f compose.rknpu.yaml up -d` and open port 8765 on a trusted LAN. For a local build from a full checkout, use `docker compose -f compose.rknpu.build.yaml up -d --build` instead.

## GHCR image

Set `export RKNPU_IMAGE=ghcr.io/deqxj00/manga-image-translator-rknpu:latest` and run `docker pull "$RKNPU_IMAGE"` to skip the local build. Pin `sha-<full commit SHA>` for repeatable deployments. The Linux ARM64 image excludes model files. Pull requests run checks only.

## Run on the board

Install Docker and a working RKNPU kernel driver. Supply a matching `models/librknnrt.so`, RKNN graphs under `models/rknpu/` and trusted OCR checkpoints and alphabets under `models/ocr/`. These artifacts are not bundled. The tested Default detector canvases are 2048×1536 and 1536×2048 after padding.

```bash
git clone https://github.com/DeQxJ00/manga-image-translator-RKNPU.git
cd manga-image-translator-RKNPU
bash rknpu.sh build
bash rknpu.sh test
mkdir -p input output
# Place your model files and input/22.jpg before the next commands.
bash rknpu.sh check --erase
bash rknpu.sh run --ocr 48px --erase 22.jpg
```

The worker writes `output/22.json` with coordinates and text. With `--erase` it also writes `22.mask.png` and `22.clean.png`. CTD masks can cover unrecognized text. Keep the source images. Existing outputs with the same basename are replaced.

Choose `48px`, `32px` or `48px_ctc`. Dynamic attention and beam search still use the CPU. See [environment overrides](docker/rknpu/example.env) and [five-page results](docker/rknpu/benchmarks.json). On one NPU core, five pages took 141.66 seconds including OCR48 and removal. This measures one run and excludes container startup.

A separate [30-page chapter test](README.md#rock-5b-实测) on the RK3588 used three NPU cores with round-robin page assignment. It took 387.02 seconds including 67.18 seconds of remote translation. The chapter run included upscaling and typesetting and used different models from the five-page CLI test.

Based on [manga-image-translator](https://github.com/zyddnys/manga-image-translator). [GPL-3.0](LICENSE).
