# Manga Image Translator · RKNPU

**实测平台为 Radxa ROCK 5B（Rockchip RK3588），运行 Linux ARM64 和 Docker。** 本仓库的板端测试数据来自这台设备。其他开发板和芯片需要另行验证驱动、RKNN 模型和运行库的兼容性。

[English](README_EN.md) · [模型文件清单](docker/rknpu/README.md#模型布局) · [实测与限制](#rock-5b-实测) · [反馈问题](https://github.com/DeQxJ00/manga-image-translator-RKNPU/issues)

命令行支持离线检测、OCR 和可选的文字擦除。运行 `bash rknpu.sh serve` 可启动[原版 Web 和 API](docker/rknpu/WEB.md)，进行图片放大、翻译、修复和排版。使用远程翻译时需连接对应服务。RKNN 模型、OCR 权重和 `librknnrt.so` 需要另行准备，仓库和镜像均不包含这些文件。

### Suwayomi 接入

[Suwayomi API 设置与接入](docker/rknpu/WEB.md#suwayomi-api)支持单页翻译、整话分组翻译和独立放大。旧客户端请将单页地址从 `/translate` 改为 `/translate/single`。

| 用途 | 路径 |
|---|---|
| 服务设置与专用 Swagger 文档 | `/settings/api`、`/suwayomi/docs`、`/suwayomi/openapi.json` |
| 同步单页、整话、仅放大 | `POST /translate/single`、`POST /translate/batch`、`POST /upscale` |
| 异步单页和整话 | `POST /translate/jobs/single`、`POST /translate/jobs/batch` |
| 任务管理与进度查询 | `/settings/jobs`、`GET /translate/jobs/{id}` |
| [前置代理优先级协议](docker/rknpu/SUWAYOMI_PRIORITY.md) | 提交时可传 `priority`，排队时可用 `PATCH /translate/jobs/{id}/priority` 调级 |

## 快速开始

### Docker Compose 启动 Web 和 API

适用于已安装 Docker Compose 和 RKNPU 驱动的 Linux ARM64 设备。可直接使用 GHCR 镜像，无需在开发板上编译。**镜像不包含运行库和模型，请先准备自己的 RK3588 模型包。** 仓库根目录的 `docker-compose.yml` 供上游应用使用，以下命令显式指定 RKNPU 配置。

**1. 准备目录和设备**

下载 [compose.rknpu.yaml](compose.rknpu.yaml) 并进入文件所在目录，或克隆仓库并进入根目录。用普通用户执行以下命令。

```bash
mkdir -p models models-settings benchmark-samples result
for dev in /sys/class/drm/card[0-9]*/device/driver; do
  [ -L "$dev" ] && echo "$dev -> $(readlink -f "$dev")"
done
```

找出驱动名为 `RKNPU` 的设备。实测 ROCK 5B 对应 `/dev/dri/card1`，设备组 ID 为 44。其他系统请按实际编号修改下面的第一行。以下命令仅在首次安装时创建 `.env`，如果已有该文件，请手动合并变量。

```bash
dev=/dev/dri/card1
if [ -c "$dev" ] && [ ! -e .env ]; then
  printf '%s\n' "RKNPU_DEVICE=$dev" "RKNPU_DEVICE_GID=$(stat -c %g "$dev")" \
    "RKNPU_UID=$(id -u)" "RKNPU_GID=$(id -g)" > .env
fi
```

**2. 放置模型**

将模型包解压到 YAML 同级的 `models/`，使 `models/librknnrt.so` 直接存在。已有独立模型目录时，可在 `.env` 写入 `MODEL_DIR=/data/manga-models`，指向包含 `librknnrt.so` 的目录。容器将该目录只读挂载到 `/app/models`。不要多套一层 `models/models/`。

下面以 Default 检测、48px OCR、AOT 和 Suwayomi 默认的 LaMa Large 修复为例。其他 OCR、放大、SD 和三核整话所需文件见[完整模型清单](docker/rknpu/README.md#模型布局)。

```text
./
├── compose.rknpu.yaml
├── models/
│   ├── librknnrt.so                 # 与板端驱动兼容的 ARM64 运行库
│   ├── ocr/
│   │   ├── alphabet-all-v7.txt
│   │   └── ocr_ar_48px.ckpt
│   └── rknpu/
│       ├── default_1536x2048.rknn
│       ├── default_2048x1536.rknn
│       ├── ocr48.rknn
│       ├── ocr48_512x48.rknn
│       ├── ocr48_1024x48.rknn
│       ├── mc2_320.rknn            # 可选，Suwayomi 漫画上色
│       ├── aot.rknn                # Default 修复
│       ├── balanced256.rknn        # LaMa Large
│       └── upscale/                # 按需放入放大模型
├── models-settings/                # 网页设置及密钥，需可写，请勿公开
├── result/                         # 输出和临时文件，需可写
└── benchmark-samples/              # 可选演示图
```

使用三核整话模式时，选择 Default 1536、48px CTC、Default (AOT)。在上面的目录中另备以下文件。

- `models/ocr/ocr-ctc.ckpt` 和 `models/ocr/alphabet-all-v5.txt`
- `models/rknpu/` 下的 `ctc_384x48.rknn`、`ctc_640x48.rknn`、`ctc_768x48.rknn` 和 `ctc_1152x48.rknn`
- 如启用 waifu2x 翻译前放大，还需 `models/rknpu/upscale/cunet.rknn`

**3. 拉取镜像并启动**

```bash
docker compose -f compose.rknpu.yaml config -q
docker compose -f compose.rknpu.yaml pull
docker compose -f compose.rknpu.yaml up -d
docker compose -f compose.rknpu.yaml ps
docker compose -f compose.rknpu.yaml logs --tail=50
docker compose -f compose.rknpu.yaml exec manga-rknpu ls -l /app/models /app/models/ocr /app/models/rknpu
```

浏览器打开 `http://<开发板IP>:8765/`，在 `/settings/translation` 配置翻译服务，进入 `/settings/api` 调整 Suwayomi 参数。上传一张图验证模型推理，健康检查只检查 Web 服务。默认端口对局域网开放，仅在可信网络使用。可在 `.env` 中调整 `RKNPU_PORT=8765` 和 `RKNPU_MEMORY=7g`。7 GiB 是容器内存上限，低于该值时整话三核模式会回退到逐页处理。

**可选：从源码构建。** 在完整仓库根目录完成上述设备和模型准备后，使用 [compose.rknpu.build.yaml](compose.rknpu.build.yaml) 替代第 3 步。两个配置使用同一容器名和端口，选择其中一种即可。

```bash
docker compose -f compose.rknpu.build.yaml up -d --build
docker compose -f compose.rknpu.build.yaml logs --tail=50
```

更新预构建镜像时重新执行 `pull` 和 `up -d`。固定版本和发布规则见 [GHCR 说明](docker/rknpu/README.md#github-actions)。

### 命令行检测与擦除

以下命令在开发板上使用仓库脚本。已克隆仓库时直接进入仓库根目录。

```bash
git clone https://github.com/DeQxJ00/manga-image-translator-RKNPU.git
cd manga-image-translator-RKNPU
bash rknpu.sh build
bash rknpu.sh test
```

将[模型目录](docker/rknpu/README.md#模型布局)单独放在仓库旁边的 `manga-image-translator-RKNPU-models/`，并在板上设置下方的 `MODEL_DIR`。未设置时默认读取仓库根目录下的 `models/`。把自己的图片放进 `input/`。下例用 `22.jpg` 演示，替换为实际文件名。文件名相对于输入目录。

```bash
export MODEL_DIR="$PWD/../manga-image-translator-RKNPU-models"
mkdir -p input output
bash rknpu.sh check --ocr 48px --erase
bash rknpu.sh run --ocr 48px --erase 22.jpg
```

| 输出 | 内容 |
|---|---|
| `output/22.json` | 四边形坐标、识别文字、通过置信度过滤的区域数及各阶段耗时 |
| `output/22.mask.png` | CTD 生成的擦除范围 |
| `output/22.clean.png` | AOT 修复结果，掩码外保留原图像素 |

只做 OCR 时去掉 `--erase`。批量处理可写成 `bash rknpu.sh run 00.jpg 08.jpg 18.jpg`。同名结果会覆盖。擦除依据 CTD 掩码，可能包含未被 OCR 识别的文字，请保留原图。

## 支持范围

| 模块 | 容器当前能力 |
|---|---|
| Default 高清检测 | NPU 推理，复用原项目后处理。已测长边 2048，补边后 2048×1536 和 1536×2048 两种画布 |
| OCR48 / OCR32 | `--ocr 48px`（默认）或 `--ocr 32px`。多档宽度，支持投影缓存与逐步解码加速。可选[长行模型](docker/rknpu/README.md#ocr48-和-ocr32-长文字行)支持补边后宽度至 4096 px |
| CTC | `--ocr 48px_ctc`。NPU 图像特征，CPU 识别头。可选[长行模型](docker/rknpu/README.md#ctc-长文字行)支持补边后宽度至 4096 px |
| 文字擦除 | `--erase`。CTD 掩码和分块 AOT 均使用 NPU |
| Web 和 API 修复 | Default（AOT）、LaMa MPE、LaMa Large、Stable Diffusion（6 或 50 步）。见[模型准备](docker/rknpu/WEB.md#修复模型) |
| Web 和 API 放大 | [五种超分模型](docker/rknpu/README.md#web-超分辨率放大)，支持独立放大或按尺寸条件在翻译前放大 |
| Suwayomi 漫画上色 | [MC2 · Manga Colorization v2](docker/rknpu/WEB.md#漫画上色)，默认关闭，单页和整话均可开启 |
| 待接入 | Manga OCR |

OCR 的动态注意力、束搜索和文本整理仍用 CPU。Web 支持 Default、CTD、PaddleOCR 和 CRAFT 检测，也可选择 None 关闭检测，长边可选 1024、1536、2048、2560。超出固定画布时使用重叠分块。预检只检查设备、镜像和模型文件，实际推理才能确认画布与运行库兼容。

## Rock 5B 实测

### RK3588 单核命令行测试

单个 NPU 核心，5 张完整页面，174 个文字框，162 个通过 OCR48 置信度过滤。以下是一次批量运行的阶段计时，不含 Docker 启动。OCR 阶段包含首次权重加载，擦除阶段包含保存 PNG。

| 阶段 | 五页合计 | 平均每页 |
|---|---:|---:|
| Default 检测 | 23.07 秒 | 4.61 秒 |
| OCR48 | 58.15 秒 | 11.63 秒 |
| CTD + AOT | 60.44 秒 | 12.09 秒 |
| **检测、识别与擦除合计** | **141.66 秒** | **28.33 秒** |

与同一块板上的独立测试程序相比，五页坐标和识别文本全部一致，修复图逐像素一致。这衡量迁移前后的一致性，不代表文字识别正确率。OCR32 和 CTC 各另测了第 22 页。详见[逐页记录](docker/rknpu/benchmarks.json)。

### RK3588 三核整话测试

在同一台 ROCK 5B 上用 Chapter 40 的 30 页测试，采用 waifu2x CUnet ×2、Default 1536、48px CTC 和 AOT，按 18 页和 12 页分两组。三核固定轮转整页用时 **387.02 秒**，其中远程翻译 67.18 秒，本地处理 319.83 秒。该测试包含放大、翻译和排版，与上方五页命令行测试的模型和计时范围不同。

另取前 6 页的 648 次固定推理输入回放，整页轮转耗时 40.90 秒，跨页共享任务队列耗时 36.93 秒。这组数据仅覆盖模型推理及调度，不含翻译、图像前后处理和排版。共享队列为实验方案，当前整话三核模式仍按页固定轮转。适用条件见[整话翻译](docker/rknpu/WEB.md#整话翻译)。

## 部署与开发

- [环境变量示例](docker/rknpu/example.env)可调整输入、输出和模型目录。默认从 DRM 驱动查找 NPU，手动指定时可设置 `RKNPU_DEVICE`。
- [容器说明](docker/rknpu/README.md)包含离线构建、核心掩码和完整应用的启用方式。容器使用当前用户、只读模型与输入挂载，无需特权模式。
- [推理后端](manga_translator/rknpu/)与[容器测试](docker/rknpu/test_backend.py)可独立检查。CI 不连接真实 NPU。

本项目基于 [zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator)，遵循 [GPL-3.0](LICENSE)。原项目的 [中文说明](README_UPSTREAM_CN.md) 与 [English documentation](README_UPSTREAM.md) 保留供 CPU、GPU 和完整翻译流程参考。
