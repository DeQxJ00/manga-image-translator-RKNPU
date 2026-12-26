# 原版 Web 和 API · Rock 5B

**实测环境** 为 Radxa ROCK 5B（Rockchip RK3588）、Linux ARM64 和 Docker。详见[单核与三核板端测试](../../README.md#rock-5b-实测)。其他开发板和芯片的兼容性尚未验证。

服务直接加载原项目的 `server/index.html`、`server/main.py`、任务队列和 `MangaTranslator`。单个进程内的执行器串行调度板端推理，检测、OCR 和 AOT 调用 RKNN。页面脚本、样式与图标沿用上游 CDN，浏览器需要能访问这些资源。

## Suwayomi API

[Suwayomi 专用 Swagger UI](http://127.0.0.1:8765/suwayomi/docs) · [OpenAPI JSON](http://127.0.0.1:8765/suwayomi/openapi.json)

在 API 设置页点击「接口文档与调试」可打开专用文档。展开接口并点击 Try it out，选择文件或填写任务 ID，再点击 Execute。操作会调用当前服务器上的真实接口。Swagger UI 与原版 /docs 一样需要浏览器能访问 CDN，JSON 规范可直接在局域网读取。

独立放大和翻译前放大的最大宽度均默认为 1200 px，可分别清空取消限制。`/upscale` 可按原图宽度和高度设置像素范围，含上下限。留空的维度不参与判断。默认所有已填维度都须满足，也可选任一满足。未匹配时原样返回图片，响应头为 `X-Suwayomi-Result: skipped-size`。`/translate/single` 的翻译前放大有独立的同类条件，未匹配时跳过放大并继续翻译原图。

在导航栏打开 [Suwayomi API](http://127.0.0.1:8765/settings/api)，设置单图和整话接口的默认参数。点击保存后，下一次请求生效。翻译密钥和代理沿用服务端配置。NPU 核心模式按模型共享，在「模型选择与设置」保存后，网页翻译、原版 API、Suwayomi 的 `/translate/single` 和 `/upscale` 使用同一模型时都会采用该模式。原来的 `/translate/image`、`/translate/with-form/*`、流式和批量接口仍按各自请求配置运行。

| 请求 | 处理 |
|---|---|
| `POST /translate/single` | 可选上色、可选放大、检测、OCR、合并、翻译、蒙版、修复和排版。默认使用 Default 1536、48px、OpenAI 兼容服务、简体中文和 LaMa Large |
| `POST /upscale` | 仅放大，默认 waifu2x CUnet ×2，不调用翻译服务 |

两个接口都接收 multipart/form-data 的 `image` 文件字段。先在翻译设置中配置服务。选择翻译时，识别出的文本将交给所选服务。使用以下命令在宿主机验证。

```bash
curl -f -D - -F 'image=@input/22.jpg' http://127.0.0.1:8765/translate/single -o translated.png
curl -f -D - -F 'image=@input/22.jpg' http://127.0.0.1:8765/upscale -o upscaled.png
```

仅上传静态 JPEG、PNG 或 WebP，最多 16 MiB、1200 万像素、单边 8192 像素。放大后上限为 1600 万像素。合法图片处理成功时返回 PNG。未开启上色且无有效译文时返回原图。未配置翻译服务或处理失败时返回原图。响应头 `X-Suwayomi-Result` 区分 translated、colorized、upscaled、no-text、unchanged、not-configured 和 fallback，`X-Elapsed-Ms` 表示服务端耗时。无效或不受支持的上传会返回 4xx。

### 漫画上色

在 Suwayomi API 设置页的「漫画上色」中选择 Manga Colorization v2（MC2）。默认关闭。将独立模型 `mc2_320.rknn` 放入宿主机的 `models/rknpu/`，容器内路径为 `/app/models/rknpu/mc2_320.rknn`。缺少文件时页面禁用该选项，显式请求上色返回 422。模型适用于 RK3588，基于原项目 MC2 生成器转换，输入为 320 × 320 灰度图，不需要额外安装 PyTorch 上色权重或 FFDNet。

以下四个翻译接口接受可选 multipart 字段 `colorizer`。省略时沿用服务器设置，`none` 强制关闭，`mc2` 仅为本次请求开启。对同一张图分别缓存彩色和原图结果的客户端，应将上色选项纳入缓存键。`/upscale` 只放大，不上色。

- `/translate/single`、`/translate/jobs/single`
- `/translate/batch`、`/translate/jobs/batch`

```bash
curl -f -F 'image=@input/00.jpg' -F colorizer=mc2 http://127.0.0.1:8765/translate/single -o colored.png
curl -f -F 'archive=@chapter.cbz' -F colorizer=mc2 -F priority=2 http://127.0.0.1:8765/translate/jobs/batch
```

上色先于放大和检测，按原图亮度和透明度还原尺寸。长宽比超过 2:1 时沿长边分块，最多 8 块，重叠区混合颜色。原有放大及恢复尺寸设置继续生效。单页无文字或译文未变时保留上色图，同步响应头为 `X-Suwayomi-Result: colorized`。开启上色的整话逐页推理，分组翻译和优先级调度保持不变。MC2 的单核或三核融合模式在「模型选择与设置」中共享，默认三核融合。

### 连续单页

使用 OpenAI 兼容服务时，`/translate/single` 和 `/translate/jobs/single` 共享单页队列。相同设置版本的连续单页可重叠处理。异步任务按优先级启动，同级按入队顺序。等待远程译文时，最多提前处理下一张，最多两页同时在途。每页使用独立的翻译请求、上下文和结果，按各自完成时间返回。客户端逐张等待结果再提交时没有重叠收益。

模型仍轮流使用 NPU。同级或更高优先级的译文返回后，另一页会在放大、检测、OCR、文本合并等步骤之间让出设备，因此首张返回有时会稍晚。异步单页的 `stage=waiting_render` 表示译文已返回、等待合成。同级交接时，前处理页显示 `status=running`、`stage=paused`。若给更高优先级的译文让出设备，则显示 `status=paused` 并保留步骤。整话不会与单页同时推理。高优先级异步单页可以在低优先级异步整话暂停期间继续使用上述优化。同步整话、仅放大和原版 Web 不参与优先级抢占。

### 整话翻译

等待远程译文期间，板端会预处理同一请求的下一组。异步整话到达最后一组时，还会检查排队的下一个异步任务。若也是同优先级整话、设置版本相同且运行模式兼容，可复用其提前完成的放大、检测、OCR 和文本合并。客户端应在当前任务结束前提交下一话，队列为空时无法提前处理。单页不参与整话分组预处理。

只预处理后一组，串行模式每次一页，三核模式每次最多三页。译文返回后，三核模式在放大、检测、OCR、合并之间检查并保存中间结果，逐页模式等当前页预处理结束，随后优先修复和排版。每组单独请求翻译，保持页码与 ZIP 顺序。提前处理的像素和蒙版缓存在结果目录的匿名临时文件中，请预留磁盘空间。异步进度中的 `prefetching` 表示正在等待译文并预处理下一组，`prefetched` 表示队列中的任务已提前处理部分或全部首组页面。已完成页数只统计合成结果。

整话接口默认开启三核心整页并行，按原始页码固定分配 NPU 核心，覆盖单模型核心模式。适用于关闭上色的 Default 1536、48px CTC、AOT，放大关闭或使用 waifu2x。冷启动至少 3 页且每组上限至少 3，容器内存上限至少 7 GiB。仅处理放大后不超过 1536×2048、长宽比不超过 2 的竖页或方页，最大一组像素预算 4800 万。其他配置、内存不足或预加载失败则回退到逐页处理。响应头 `X-Page-Mode` 返回 `parallel` 或 `serial`。

常用 RKNN 实例跨组复用，整话合成结束后空闲 60 秒再释放。兼容的整话请求及 waifu2x 放大可复用并重新计时。切换到其他任务、异常退出或服务关闭会提前清理。等待翻译和处理过程中不计空闲时间。

在 Suwayomi API 设置页选择已配置的 OpenAI 兼容服务，设置每次合并提交给翻译服务的页数上限（默认 18，可设 1–100），保存后可试跑。整话客户端调用 `POST /translate/batch`。Suwayomi 的单图转换规则继续使用 `/translate/single` 或 `/upscale`，不会自动合并逐页请求。

```bash
curl -f -F 'images=@01.jpg' -F 'images=@02.png' http://127.0.0.1:8765/translate/batch -o chapter.zip
curl -f -F 'batch_limit=12' -F 'archive=@chapter.cbz' http://127.0.0.1:8765/translate/batch -o chapter.zip
```

多张 `images` 按上传顺序处理。网页试跑先按文件名自然排序。单个 `archive` 支持未加密的 ZIP 或 CBZ，按路径自然排序，读取 JPEG、PNG、WebP，跳过隐藏文件和其他类型。请求和解压后的图片合计各限 128 MiB，整话接口不按单页文件大小或总页数拒绝上传。整包超限返回 413。已有整话任务时返回 429。

整话沿用翻译前放大条件、检测、OCR、修复和排版设置。按原始页序分组，每组有文字时仅合并提交一次翻译，整组无文字则跳过翻译。默认上传 40 页分为 18、18、4 页，最后返回一个完整 ZIP。客户端可提交可选的 multipart 正整数字段 `batch_limit`，与服务器配置取较小值，仅对本次请求生效。例如传 12 时这 40 页按 12、12、12、4 页处理。响应头 `X-Batch-Limit` 和 `X-Batch-Count` 分别表示实际每组上限和分组数。模型上下文或输出长度不足、编号不完整或重复时返回 502，不自动重试。返回 ZIP 内为 `0001.png` 起的连续页码，无文字页保留位置。响应头 `X-Page-Count`、`X-Region-Count`、`X-Translation-Requests`、`X-Elapsed-Ms` 分别记录页数、文本框数、翻译请求次数和总耗时。客户端请为整话预留足够的等待时间。

### 在 Suwayomi 中使用

1. 选中 API 设置页中适合当前网络的地址并复制。两个容器同在默认 bridge 时使用翻译容器的 IP，重建后需重新核对。若同在支持 Docker DNS 的自定义网络，可用 `http://manga-rknpu:8765/translate/single` 或 `http://manga-rknpu:8765/upscale`。不要把容器内的 127.0.0.1 当作宿主机。
2. 先在用户的阅读时图片转换规则（serveConversions）里为 image/jpeg、image/png 或 image/webp 设置目标地址。每条规则只选一个接口。若需先放大再翻译，在 /translate/single 的参数中设置翻译前放大。
3. 连接超时可设 PT10S，调用超时可设 PT5M。排队或 SD 50 步时需留更长时间。若已有放大规则，请先备份。服务器的 downloadConversions 会写入下载目录，建议验证阅读效果后再启用。
4. 仅在可信网络内使用。接口没有独立身份认证，请保留宿主机回环绑定，不要将服务直接发布到公网。

## 启动

按[模型清单](README.md)准备 Default、OCR48、AOT 和运行库。在板端仓库根目录运行以下命令。

```bash
bash rknpu.sh build
MODEL_DIR=/path/to/models bash rknpu.sh serve
docker logs --tail 20 manga-rknpu
```

离线构建使用 `bash rknpu.sh build --offline`。除了 requirements.txt 的预编译依赖，需在 wheels 内准备适用于 Python 3.11 ARM64 的 PyHyphen 4.0.4 和 Dockerfile 指定提交编译的 pydensecrf 1.0.post1。

服务没有账号认证。Compose 若发布 `8765:8765`，可直接通过 `http://板端IP:8765/settings/translation` 管理配置。所有能访问端口的设备都能修改设置，请仅在可信网络使用。

使用 `rknpu.sh serve` 时默认仅绑定板端 127.0.0.1，端口可用 RKNPU_PORT 修改。在电脑上运行并保持 SSH 连接。

```sh
ssh -NT -L 127.0.0.1:8765:127.0.0.1:8765 rock5b
```

打开[原版页面](http://127.0.0.1:8765/)，选图后点击 Start Translating。Show Gallery 可以查看结果。历史图片保存在 512 MiB 临时文件系统，容器停止后清空，请及时下载。

- Custom OpenAI 使用 OpenAI 兼容的 Chat Completions。请将以下变量保存到仓库之外的私有文件，每行一个，权限设为 600。启动时设置 `RKNPU_TRANSLATOR_ENV=/绝对路径/translator.env`。配置齐全后，API 和网页默认使用此翻译器。网页会保留用户后续主动选择的翻译器。仅将识别出的文字及翻译提示发给服务，HTTP 连接不加密。

  ```dotenv
  CUSTOM_OPENAI_API_BASE=https://api.example.com/v1
  CUSTOM_OPENAI_MODEL=gpt-6-luna
  CUSTOM_OPENAI_API_KEY=replace-with-your-key
  ```

- Original 保留原文并重新排版。No Text 用于擦字。
- 有道和百度需要在启动容器前导出对应的 YOUDAO_APP_KEY、YOUDAO_SECRET_KEY 或 BAIDU_APP_ID、BAIDU_SECRET_KEY。选择它们会将识别文字发送给相应的翻译服务。未配置密钥时请用 Original 或 No Text。
- 检测提供 Default、CTD、PaddleOCR、CRAFT 和 None，长边可选 1024、1536、2048、2560。较大图片会重叠分块，边界可能影响检测。识别可选 48px、32px、48px CTC，请备齐对应权重。修复可用 Default（AOT）、LaMa MPE、LaMa Large、SD、None 或 Original。AOT 和 LaMa 的 516、1024、2048、2560 为处理长边上限，不放大小图。灰色选项标明未配置或未接入。

## 图片对比与处理详情

在 Show Gallery 中点击缩略图或“对比与详情”。支持滑动对比、左右并排、原图和结果单独查看、放大及下载。每张新图片的详情保存在同一结果目录中。

- original.png 为原图的无损 PNG，final.png 为处理结果，report.json 为本次执行的参数、耗时和设备记录。删除图库条目时一起删除，临时图库随容器停止清空。
- 分步耗时按服务端处理进度计时，不含排队和传输，只列实际运行的步骤。CPU 负责调度、图像处理和 OCR 动态解码。远端翻译硬件未知。
- models 按实际调用汇总。NPU 核编号从 0 开始。single 为单核，fused 为掩码 7 的三核融合，parallel 为多个独立上下文分图块运行。LaMa 仅在图块足够时才使用全部三个核心。核心掩码表示运行配置，不等同于实时利用率。每个模型的累计执行时间不含加载，多个核心并行时不能相加作为页面总耗时。
- /translate/json 与 /translate/with-form/json 直接返回 report 字段。普通 API 不额外保存原图，仅 Web 图库保存对比文件。旧图没有报告时只能显示结果。

## 文字检测

| 网页 | detector.detector | MODEL_DIR/rknpu 下的文件 |
|---|---|---|
| Default | default | default_1536x2048.rknn 或 default_2048x1536.rknn |
| CTD | ctd | ctd.rknn |
| PaddleOCR | paddle | paddle.rknn，512×512 双输出，固定单核（核心掩码 4） |
| CRAFT | craft | craft.rknn，384×384，包含 RefineNet 的文字和连接分数图 |
| None | none | 无需检测模型，跳过文字识别、翻译和修复 |

PaddleOCR 在这里负责定位文字，识别继续使用 OCR 下拉菜单中的模型。CRAFT 在高分辨率下需要较多图块。None 仍会返回图片，JSON 中的 translations 为空数组。检测器与修复器的 None 作用不同。

```bash
curl -F "image=@22.jpg" -F 'config={"detector":{"detector":"paddle","detection_size":1536},"translator":{"translator":"original"}}' http://127.0.0.1:8765/translate/with-form/json -o paddle.json
```

## 修复模型

网页根据板端实际模型文件启用下拉选项。服务按请求加载模型，使用原项目提供的 RGB 图和文字掩码，合成时只替换掩码内像素。下面的文件路径相对于 MODEL_DIR/rknpu。

| 选项 | inpainter.inpainter | 所需文件 |
|---|---|---|
| Default | default | aot.rknn |
| LaMa MPE | lama_mpe | packed256.rknn |
| LaMa Large | lama_large | balanced256.rknn |
| SD | sd | sd/ 下的完整文件组 |

LaMa 使用 256×256 图块和 192 像素步长。默认三个独立 NPU 核心分配图块，启动时设置 RKNPU_LAMA_CORES=1 可改用单上下文。必须使用适配的打包模型，MPE 输入含位置与方向，Large 使用缩放后的输入和输出。分块边界可能有接缝。

SD 使用固定 256×256 画布，分辨率下拉框在此模式禁用。6 步适合预览，50 步需要数分钟，会占用当前队列。细网点和大面积修复效果可能不如 LaMa。将以下文件放在同一个 sd/ 目录。

- ready-tag.rknn、selected_tags.csv
- clip.rknn、merges.txt、vocab.json、embeddings.npz
- sdenc.rknn、sddec.rknn、mmunet00.rknn 到 mmunet25.rknn

使用与这些 RKNN 配套的 SD 1.5 inpaint 权重执行 `python docker/rknpu/export_sd_embeddings.py checkpoint.safetensors "$MODEL_DIR/rknpu/sd/embeddings.npz"`。该脚本只提取 CLIP 词表嵌入、位置嵌入和 UNet 时间步权重。RKNN 模型另备，不随镜像发布。

## 原版 API

切换模型时保留现有翻译参数。以下示例只擦字，返回完整 PNG。

```bash
curl -F "image=@22.jpg" -F 'config={"translator":{"translator":"none"},"inpainter":{"inpainter":"lama_mpe"}}' http://127.0.0.1:8765/translate/with-form/image -o mpe.png
curl -F "image=@22.jpg" -F 'config={"translator":{"translator":"none"},"inpainter":{"inpainter":"sd","sd_steps":6}}' http://127.0.0.1:8765/translate/with-form/image -o sd.png
```

[Swagger](http://127.0.0.1:8765/docs) · [OpenAPI](http://127.0.0.1:8765/openapi.json)

```sh
curl -F "image=@22.jpg" http://127.0.0.1:8765/translate/with-form/json -o result.json
curl -F "image=@22.jpg" http://127.0.0.1:8765/translate/with-form/image -o result.png
curl -X POST http://127.0.0.1:8765/queue-size
```

PowerShell 使用 curl.exe。网页默认简体中文，API 沿用上游默认英文。配置好自定义翻译器后，可用以下命令指定简体中文。

```bash
curl -F "image=@22.jpg" -F 'config={"translator":{"translator":"custom_openai","target_lang":"CHS"}}' http://127.0.0.1:8765/translate/with-form/image -o translated.png
```

可通过 config 表单字段传入原版 JSON 配置，例如 `{"translator":{"translator":"none"},"ocr":{"ocr":"48px"}}`。原版网页使用 /translate/with-form/image/stream/web，脚本直接取完整图片请用 /translate/with-form/image。JSON 接口 /translate/json 支持 image 为图片 data URI，板端禁用远程 URL 取图和外部执行器注册。

单图限静态 JPEG、PNG、WebP，最大 16 MiB、1200 万像素、单边 8192 像素。每个 POST 需要 Content-Length，整次请求限 32 MiB。避免同时运行 CLI 推理。

用 `docker stop manga-rknpu` 停止服务，`docker start manga-rknpu` 恢复。请在停止前运行 `bash docker/rknpu/backup-gallery.sh /path/to/new-directory`，确认所有图片校验通过。临时挂载不能依靠 docker cp 备份。更新镜像后需移除已停止的旧容器并重新执行 serve。

### 异步翻译任务

旧版 Suwayomi 的单页地址已移至 `POST /translate/single`，请更新客户端。同步整话接口仍为 `POST /translate/batch`。原版 Web 流式接口不变。

[异步任务页](http://127.0.0.1:8765/settings/jobs) 和下列接口使用同一任务列表。原版 Web 和同步 API 共用板端执行器，但不在此列表中。服务内所有访问者均能查看、下载或取消任务，仅适合受信任的局域网。

| 方法与路径 | 行为 |
|---|---|
| POST /translate/jobs/single | multipart 上传一个 image，可选 priority |
| POST /translate/jobs/batch | 多个 images 或一个 archive，可选 batch_limit 和 priority，图片限制与同步整话相同 |
| GET /translate/jobs | 最新提交在前 |
| GET /translate/jobs/{id} | 查询状态、阶段、页数、优先级、队列位置及抢占状态 |
| PATCH /translate/jobs/{id}/priority | JSON `{"priority":0}`，仅 queued 可调，成功返回更新后的任务 |
| GET /translate/jobs/{id}/result | 下载图片或 ZIP，未完成返回 409 |
| POST /translate/jobs/{id}/cancel | 取消排队任务，运行中的任务在后续进度检查点停止 |
| DELETE /translate/jobs/{id} | 删除已结束的任务及结果 |

提交成功返回 HTTP 202 和包含 `id` 的 JSON。获得 ID 后即可断开。建议每 2 秒查询一次，直到 `status` 为 `completed`、`failed` 或 `cancelled`。其他状态包括 `queued`、`running`、`paused`、`cancelling`。仅 completed 可以下载。无译文的单页开启上色时返回上色图，否则返回原图。

```bash
base=http://127.0.0.1:8765/translate/jobs
curl -f -F 'image=@page.png' "$base/single"
curl -f -F 'archive=@chapter.cbz' "$base/batch"
id=替换为整话任务ID
curl -f "$base/$id"
# 任务完成后下载
curl -f "$base/$id/result" -o chapter.zip
```

`queue_position` 从 1 开始，仅计算异步队列，非排队任务为 0。`stage` 是当前阶段，`pages_completed` 和 `pages_total` 为已合成及总页数，`elapsed_seconds` 包含排队和暂停时间。最多同时接收 11 个未结束任务，满额返回 429。任务结束 60 分钟后自动清理，服务重启后记录及结果丢失。不存在或已过期返回 404。

#### 异步优先级与恢复

`priority` 为 0 当前阅读、1 预载、2 阅读触发整话补齐、3 手动或下载后翻译（默认）。数值越小越先启动，同级按首次入队顺序。高优先级任务可在逐页或最多 3 页的并行处理边界抢占低优先级异步整话。暂停时 `status=paused`、`preempted=true`，阶段和已合成页数保留。恢复后 `preempted=false`。若三核常驻模型无法重新分配，按单路 NPU 继续。提交、调级、轮询和错误处理示例见[前置代理对接协议](SUWAYOMI_PRIORITY.md)。
