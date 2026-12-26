# Suwayomi 前置代理对接协议

适用于 RKNPU 服务的异步翻译任务。交互文档位于 `/suwayomi/docs`，机器可读定义位于 `/suwayomi/openapi.json`。同步翻译、仅放大和原版 Web 保持原接口，不参与异步任务调级。

## 提交与调级

| 方法与路径 | 请求 | 成功响应 |
| --- | --- | --- |
| POST `/translate/jobs/single` | multipart，文件 `image`，可选整数 `priority` | 202 任务对象 |
| POST `/translate/jobs/batch` | multipart，重复的 `images` 或一个 `archive`，可选整数 `batch_limit`、`priority` | 202 任务对象 |
| PATCH `/translate/jobs/{id}/priority` | application/json，仅含 `{"priority":0}`，必须为整数 | 200 更新后的任务对象 |
| GET `/translate/jobs/{id}` | 无 | 200 任务对象 |
| GET `/translate/jobs` | 无 | 200 任务数组，按提交时间倒序 |
| GET `/translate/jobs/{id}/result` | 无 | 200 单页图片或整话 ZIP |
| POST `/translate/jobs/{id}/cancel` | 无 | 200 任务对象，继续轮询至终态 |
| DELETE `/translate/jobs/{id}` | 仅适用于终态 | 200 `{"deleted":true}` |

| priority | 代理用途 |
| --- | --- |
| 0 | 当前阅读页 |
| 1 | 阅读预载页 |
| 2 | 阅读触发的整话补齐 |
| 3 | 手动或下载后自动翻译。旧客户端不传时使用此值 |

数字越小越先启动。同级按服务端校验完成后的原始入队顺序 FIFO，调级保留该顺序。每次提交产生独立任务。整话调级作用于整个任务，无法单独提升其中某页。代理可将当前页和预载页单独提交，整话补齐时排除已提交的页，自行维护页码映射。

服务要求 POST 提供 Content-Length。单页和整话均支持可选 multipart 字段 `colorizer`，`mc2` 开启上色，`none` 关闭。省略时读取 Suwayomi 设置，默认关闭。单次覆盖不修改设置。不同上色选项应分别缓存，详见[漫画上色](WEB.md#漫画上色)。

单页支持静态 JPEG、PNG、WebP，最多 16 MiB、1200 万像素、单边 8192 像素。整话 `images` 按提交顺序，ZIP 或 CBZ 按路径自然排序。整话请求大小和解压后的图片总量分别限 128 MiB。`batch_limit` 为正整数，决定每次合并翻译的最大页数，取服务端设置（默认 18）与客户端值的较小者，不限制整话总页数。

```bash
base=http://127.0.0.1:8765/translate/jobs
curl -f -F 'image=@page.png' -F priority=1 "$base/single"
curl -f -F 'archive=@chapter.cbz' -F batch_limit=18 -F priority=2 "$base/batch"

# 用户翻到预载页，复用单页提交返回的 id
id=替换为单页任务ID
curl -i -X PATCH -H 'Content-Type: application/json' -d '{"priority":0}' "$base/$id/priority"
curl -f "$base/$id"
# 仅在 completed 后下载，按 Content-Type 识别单页格式
curl -f "$base/$id/result" -o page.bin
```

## 查询与恢复

下例是整话已合成 6 页时被更高优先级任务暂停的响应。

```json
{
  "id": "c452fb07eabb49fe99e87c4e27241e63",
  "kind": "batch",
  "status": "paused",
  "stage": "compositing",
  "pages_completed": 6,
  "pages_total": 18,
  "elapsed_seconds": 61.24,
  "priority": 3,
  "queue_position": 0,
  "preempted": true
}
```

- `id` 在调级、暂停、恢复期间保持不变。`kind` 为 `single` 或 `batch`。
- `queue_position` 只统计等待启动的异步任务，从 1 开始。其他状态均为 0。列表展示顺序独立于执行顺序。
- `pages_completed` 只计已合成页，已检测、已识别或已翻译的页面可能尚未计入。`elapsed_seconds` 包含排队和暂停时间。
- `status=queued` 时可升降优先级，包括 `stage=prefetched` 的任务。进入 `running` 后继续查询原 ID。
- `status=paused` 表示整话或单页因更高优先级任务而等待恢复，`preempted=true`。保留阶段和页数，恢复后变回 `running`、`preempted=false`。该布尔值只表示当前状态。
- 单页 `status=running` 时可能出现 `stage=waiting_render`（译文已返回，等待合成）或 `stage=paused`（同级单页之间短暂让出设备）。此时 `preempted=false`。客户端用 `status` 判断生命周期，允许出现新的阶段名。
- `cancelling` 仍在收尾。仅 `completed`、`failed`、`cancelled` 是终态。仅 `completed` 可下载。单页没有有效译文时，开启上色返回上色图，否则返回原图。整话 ZIP 按顺序包含 `0001.png`、`0002.png` 等文件。

## 单页优化与整话抢占

1. P3 整话运行时，P0 当前页、P1 预载页到达。整话在下一安全边界暂停，逐页模式按页检查，三核并行按每轮最多 3 页检查。已开始的 NPU 推理会执行完。
2. P0 先处理。使用相同设置版本和 OpenAI 兼容服务时，P0 等待远端译文期间可以处理 P1 的放大、检测、OCR。每页独立请求、独立返回，最多两张单页在途。若整话仍占用一个远程请求名额，单页重叠会受限。
3. P0 译文返回时，P1 前处理在下一步骤边界让出设备，返回 `status=paused` 并保留原步骤。已开始的合成不会被强制打断。P0 仍在等译文时，P1 可以先完成。代理应按 ID 匹配结果。已运行的单页不会被重新排队，两个单页名额都在使用时，新 P0 需要等待。
4. 所有比 P3 优先的任务处理完后，P3 继续原组，复用已有中间结果、翻译请求和 ZIP。若三核常驻模型重新申请内存失败，改为单路 NPU 继续。持续有高优先级任务到达时，低优先级任务可能长时间等待。

## 代理异常处理

建议按图片和翻译设置保存任务 ID，每 2 秒轮询一次。提交成功即可断开连接。服务最多同时接收 11 个未结束任务，建议代理给当前阅读页预留名额。终态保留 60 分钟，重启会清空记录和结果。所有客户端共享任务，仅适合可信网络。

| HTTP | 处理建议 |
| --- | --- |
| 404 | 任务不存在、过期或已删除。检查本地缓存后再决定是否重新提交。 |
| 409 | 调级时任务已离开队列。GET 原 ID 继续追踪，避免重复上传。未完成就下载或未结束就删除也会返回 409。 |
| 413 / 415 | 检查大小限制、图片类型或压缩格式。 |
| 422 | 检查参数范围、文件字段和翻译服务配置。PATCH 不接受字符串、布尔值或额外字段。 |
| 429 | 容量已满，退避后再试。P0 不会自动挤掉已有任务。 |
