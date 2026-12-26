# Rock 5B Docker 推理

**实测环境** 为 Radxa ROCK 5B（Rockchip RK3588）、Linux ARM64 和 Docker。详见[单核与三核板端测试](../../README.md#rock-5b-实测)。其他开发板和芯片的兼容性尚未验证。

适用 RK3588、Linux arm64 和已加载的 RKNPU 驱动。当前提供批量文字检测、识别和可选的文字擦除，输出 JSON、清理后的 PNG 和掩码。批处理命令不调用翻译服务，不做排版。原版 Web 服务支持翻译和排版。主项目未设置 `MANGA_RKNPU=1` 时继续使用原有模型。

## 构建和运行

[Compose 启动与模型目录示例](../../README.md#docker-compose-启动-web-和-api)提供 [GHCR 版](../../compose.rknpu.yaml)和[源码构建版](../../compose.rknpu.build.yaml)。两者默认使用 YAML 同级的 `models/`，可通过 `.env` 中的 `MODEL_DIR` 指向下方的独立模型目录。以下命令适用于不使用 Compose 的场景。

在仓库根目录、Rock 5B 上构建。常规构建从软件源安装依赖。没有网络时，把适用于 CPython 3.11/aarch64 的依赖包放在 `docker/rknpu/wheels/`，并为构建增加 `--network none --build-arg PIP_NO_INDEX=1`。基础镜像需事先存在。

```bash
docker build -f docker/rknpu/Dockerfile -t manga-rknpu:rock5b .
export MODEL_DIR=/data/models INPUT_DIR=/data/input OUTPUT_DIR=/data/results
bash docker/rknpu/run.sh --ocr 48px --erase /input/00.jpg /input/08.jpg
```

命令中的 `/input` 是容器内路径。不同输入需要不同文件主名。同名输出会被覆盖。省略 `--erase` 时只输出 OCR JSON。擦除模式会处理 CTD 掩码内的全部文字，未按翻译结果筛选。JSON 保留所有 Default 框，低置信度过滤后对应文字可为空。

[Web 与 API](WEB.md) 使用 `bash rknpu.sh serve` 启动，默认仅绑定 127.0.0.1:8765。批处理脚本默认禁用网络、使用只读根文件系统、绑定当前用户和 NPU 设备组。可通过 `RKNPU_DEVICE` 改设备，默认 `/dev/dri/card1`。先用 `readlink -f /sys/class/drm/card1/device/driver` 确认设备指向 RKNPU。不要将容器设为特权模式。核心掩码 `MANGA_RKNPU_CORE` 默认 1，可选 2、4 或 7。本轮仅验证 1，其他模式取决于板端驱动和模型。

## 模型布局

推荐在 Rock 5B 上将模型和仓库放在同一父目录。目录名可以自定，`MODEL_DIR` 必须指向直接包含 `librknnrt.so` 的那一层。

```text
manga-image-translator-RKNPU/         代码仓库
manga-image-translator-RKNPU-models/  MODEL_DIR
├── librknnrt.so
├── ocr/                              字典与 OCR 解码权重
├── rknpu/
│   ├── *.rknn                        检测、识别、AOT、LaMa
│   ├── upscale/                      放大模型
│   ├── sd/                           Stable Diffusion 和可选 CPU VAE
│   └── guide00/                      Web 对比页图片，可选
└── SHA256SUMS                        本地备份校验清单，可选
```

在板上的仓库根目录执行。每个新终端都需要重新设置 `MODEL_DIR`，也可以在启动脚本外部持久配置。

```bash
export MODEL_DIR="$PWD/../manga-image-translator-RKNPU-models"
(cd "$MODEL_DIR" && sha256sum -c SHA256SUMS)  # 有清单时执行
bash rknpu.sh check --ocr 48px --erase
bash rknpu.sh serve
```

Docker 将整个模型目录只读挂载到 `/app/models`。不设置变量时，脚本回退到仓库内的 `models/`。Web 设置默认保存在模型目录绝对路径后追加 `-settings` 的独立目录中。迁移已有服务时，可用 `RKNPU_SETTINGS_DIR` 指向原设置目录。不要把设置目录、翻译密钥或代理凭据放进模型包。

权重和运行库由宿主机提供，未打入镜像。请只使用可信来源的权重和与板端驱动兼容的运行库。不要直接重命名其他输入尺寸或量化约定的模型。

| 宿主机 MODEL_DIR 下的文件 | 用途 |
|---|---|
| librknnrt.so | RK3588 arm64 运行库 |
| rknpu/default_2048x1536.rknn、default_1536x2048.rknn | Default 横、竖画布。文件名按宽×高，长边 2048，短边向上补齐到 256 的倍数。其他尺寸使用补边或重叠分块，至少需要其中一个画布 |
| rknpu/ctd.rknn、aot.rknn | 可选擦除。1024 检测掩码与 256 图块修复 |
| rknpu/paddle.rknn、craft.rknn | PaddleOCR、CRAFT 文字检测 |
| rknpu/mc2_320.rknn | 可选，Suwayomi 漫画上色 MC2，默认关闭 |
| rknpu/balanced256.rknn、packed256.rknn | LaMa Large、LaMa MPE |
| rknpu/upscale/ 下的 cunet、manga、real、video、sr（.rknn） | 五种放大模型 |
| rknpu/sd/ | ready-tag、clip、sdenc、sddec、mmunet00 至 mmunet25 的 .rknn 文件，以及 embeddings.npz、vocab.json、merges.txt、selected_tags.csv |
| ocr/ocr_ar_48px.ckpt、alphabet-all-v7.txt | 48px 字典与解码权重 |
| rknpu/ocr48.rknn、ocr48_512x48.rknn、ocr48_1024x48.rknn | 48px 图像特征 |
| rknpu/ocr48kv.rknn、ocr48d0.rknn 至 ocr48d5.rknn | 成套可选。投影缓存、逐步前馈层与分类 |
| ocr/ocr.ckpt、alphabet-all-v5.txt | 32px 字典与解码权重 |
| rknpu/ocr32.rknn、ocr32_512x32.rknn、ocr32_768x32.rknn | 32px 图像特征 |
| rknpu/ocr32kv.rknn、ocr32d0.rknn 至 ocr32d2.rknn | 成套可选。32px 加速解码 |
| ocr/ocr-ctc.ckpt、alphabet-all-v5.txt | 48px_ctc 字典与解码权重 |
| rknpu/ctc_384x48.rknn、ctc_640x48.rknn、ctc_768x48.rknn、ctc_1152x48.rknn | 48px_ctc 图像特征 |
| rknpu/ctc_1536x48.rknn、ctc_2048x48.rknn、ctc_2560x48.rknn、ctc_3072x48.rknn、ctc_4096x48.rknn | 可选的 CTC 长行特征模型 |
| rknpu/ctc_641x48.rknn、ctc_642x48.rknn、ctc_643x48.rknn | 配合原有 640 档，校正超宽文字行右端的卷积特征 |

### OCR48 和 OCR32 长文字行

可选扩展包解压到包含 `librknnrt.so` 的模型根目录。保留基础模型、解码模型和原始权重。在根目录运行 `sha256sum -c SHA256SUMS-ocr-wide` 校验新增的 17 个文件。

- 在 `rknpu/` 下按照 `ocr48_宽度x48.rknn` 和 `ocr32_宽度x32.rknn` 命名。两者各有 1536、2048、2560、3072、4096 五档。
- 右端对齐使用宽度 768、769、770、771。OCR32 复用基础包中的 768。请保留这些文件。
- 按矫正并缩放到固定高度后的文字行宽度计算，加 7 px 补边。基础档齐全时，48px 超过 1017 px、32px 超过 761 px 的文字行单独处理。补边后超过 4096 px 或缺少兼容档位时，仅该行的特征提取回退到 CPU。
- 增加宽度只扩展特征提取范围。极长行仍可能漏字或返回空文本，建议检查检测框是否合并了多行。

### CTC 长文字行

将上述 8 个扩展文件放入 `$MODEL_DIR/rknpu/`，保留原有四档、字典和解码权重。使用支持扩展档位的版本，选择 48px CTC 即可。模型不随镜像发布。扩展包如附有校验清单，可在模型根目录执行 `sha256sum -c SHA256SUMS-ctc-wide`。

宽度按文字框矫正到 48 像素高并补边后的张量计算，与原始页面宽度无关。普通行沿用原有分批方式。超过 1152 的行单独识别，选取能容纳它的最小可用档位。若需要额外补边，使用 640 至 643 档之一重新提取右端特征，匹配两次下采样的边界位置。超过最大可用宽度或缺少所需校正档时，仅这一行回退 CPU，不裁掉文字。整话任务结束时，可在容器日志中查找 `Chapter OCR backbone CPU fallback`，查看回退调用数、行数和耗时之和。并行调用的累计耗时可能超过实际经过时间。

未提供 kv 文件时，OCR32 与 OCR48 仅用 NPU 提取图像特征。宽度超过最大规格时会记录警告并回退到原 CPU 特征网络，不截断文字。CTC 暂保留 CPU 识别头与颜色预测。CPU 也负责几何校正、动态注意力、束搜索和结果整理。每个进程串行处理图片。

## 接入原项目

在安装完整依赖的环境下，启动前设置 `MANGA_RKNPU=1`、`MANGA_RKNPU_MODELS`（指向 rknpu 子目录）、`RKNN_LIB`，选择 Default 检测和 2048 检测尺寸。使用 CPU 设备运行混合 OCR，不同时开启 GPU。原项目的默认 AOT 修复接收项目自身提供的掩码。轻量容器的 `MANGA_RKNPU_WORKER=1` 用于精简可用模型，serve 会额外设置 `MANGA_RKNPU_SERVER=1` 以启用原版翻译和渲染流程，不应在完整主程序设置。

## GitHub Actions

[`RKNPU worker`](../../.github/workflows/rknpu.yml) 使用 ARM64 runner。修改推理代码、Web、字体、Docker 构建文件、启动脚本或工作流时，push 和 pull request 会触发构建。也可从 Actions 页面手动运行。

工作流在 Linux ARM64 上在线构建，断网运行单元测试和命令行帮助检查。它不连接 RK3588 硬件，不包含模型。PR 和其他分支仅执行检查。推送触发构建的改动到 main，或在 Actions → RKNPU worker → Run workflow 选择 main，测试成功后发布同一份镜像到 GHCR。

- 每次发布生成 `ghcr.io/deqxj00/manga-image-translator-rknpu:sha-<完整提交SHA>`，适合固定版本和回退。
- 仅当发布的提交仍是 main 当前提交时更新 `latest`，避免重新运行旧构建覆盖新版。
- 发布任务使用仓库自带的 `GITHUB_TOKEN` 和 `packages: write`，无需配置 Docker Hub 密钥。首次发布后请检查 GitHub Packages 可见性。需要匿名拉取时，在包设置中将可见性改为 Public。私有包需先登录 GHCR 并具备读取权限。
- 部署时可将 Compose 的 `image` 设为下方镜像地址。若现有配置设置了 `pull_policy: never`，请先手动拉取并核对本地镜像标签。保留原有模型、配置、设备和输出挂载。

```bash
export RKNPU_IMAGE=ghcr.io/deqxj00/manga-image-translator-rknpu:latest
docker pull "$RKNPU_IMAGE"
export MODEL_DIR="$PWD/../manga-image-translator-RKNPU-models"
bash rknpu.sh serve
```

## 单元测试

```bash
docker run --rm --network none --entrypoint python \
  -v "$PWD/docker/rknpu/test_backend.py:/app/test_backend.py:ro" \
  -v "$PWD/docker/rknpu/test_jobs.py:/app/test_jobs.py:ro" \
  manga-rknpu:rock5b -m unittest -v test_backend test_jobs
```

该测试不需要 NPU，真实设备验证需另跑上述批量命令。

## Web 超分辨率放大

在挂载的模型目录下创建 `rknpu/upscale/`，按需放入以下 RK3588 权重。文件名与输入规格必须匹配。刷新 Web 后可在检测前放大，默认关闭。模型选择与设置页可调整放大模型和核心模式。默认按图块三核并行。

| 文件 | 模型 | API upscaler | 倍率 | 输入 / 有效步长 |
| --- | --- | --- | --- | --- |
| cunet.rknn | waifu2x CUnet art | waifu2x | 2 | 132 / 96 |
| manga.rknn | MangaJaNai V1 1200p | manga | 2 | 128 / 96 |
| real.rknn | Real-ESRGAN x2plus | real | 2 | 128 / 96 |
| video.rknn | Real-ESRGAN AnimeVideo-v3 | video | 4 | 128 / 96 |
| sr.rknn | 4xESRGAN | esrgan | 4 | 64 / 48 |

前四种输入为 RGB uint8，最后一种为 BGR float32 0–1。放大后上限为 1600 万像素，以限制容器内存占用。API 示例为 `{"upscale":{"upscaler":"waifu2x","upscale_ratio":2,"revert_upscaling":true}}`。倍率必须匹配。恢复原尺寸仅影响最终输出。

## 模型选择与设置

在 `/settings/models` 选择检测、识别、放大和修复模型，保存后同步到当前浏览器的翻译主页。核心模式由板端保存，下一次任务生效。对照样例、优缺点与实测耗时请查看 `/settings/guide`。独立的分步测试 API 保留以兼容既有脚本。

## SD 的 CPU VAE

编码和解码默认使用 NPU 三核融合。手动选择 CPU 时，ncnn 每次推理使用 4 个线程。模型按需加载并缓存在进程内。UNet 继续使用 RKNN。升级已有服务时，已保存的设备选择优先，可在“模型选择与设置”中分别切换 VAE Encoder 和 VAE Decoder。

保留原有的 SD RKNN 文件。将对应的 sdenc.onnx 和 sddec.onnx 放在独立目录，使用 pnnx 导出与当前 256 像素流程匹配的 CPU 权重。

```bash
pnnx sdenc.onnx fp16=0 optlevel=2
pnnx sddec.onnx fp16=0 optlevel=2
```

把生成的 sdenc.ncnn.param、sdenc.ncnn.bin、sddec.ncnn.param 和 sddec.ncnn.bin 放到 models/rknpu/sd/。编码器输入为 RGB 256×256，输出为 4×32×32。解码器方向相反。替换权重后重新启动服务以清除缓存。

缺少 CPU 权重或推理输出无效时，对应步骤会尝试回退至 NPU 融合。可在单页报告的“模型与设备”查看实际设备。CPU 和 NPU 的数值精度不同，修复区域可能有差异。
