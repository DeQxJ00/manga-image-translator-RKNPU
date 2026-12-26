"""Suwayomi-only Swagger UI, independent of the upstream server schema."""
from functools import lru_cache

from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.openapi.utils import get_openapi

SCHEMA = "/suwayomi/openapi.json"
SYNC = "同步处理"
ASYNC = "异步提交"
MANAGE = "任务管理"
SINGLE = "上传一张静态 JPEG、PNG 或 WebP。文件上限 16 MiB，最多 1200 万像素，单边最多 8192 像素。"
TRANSLATE_SINGLE = (SINGLE + " 使用 OpenAI 兼容服务时，连续提交的同步和异步单页可在等待译文时提前处理下一张。"
                    "每页独立翻译，最多两页同时在途，返回顺序可能与提交顺序不同。整话任务不参与此优化。")
BATCH = ("使用多个 images 字段按提交顺序上传，或上传一个 ZIP / CBZ，按路径自然排序。两种方式只能选一种。"
         "上传请求和解压后图片总量分别不超过 128 MiB。整话需要已配置的 OpenAI 兼容服务。"
         "每组有文字时合并翻译一次，无文字则跳过翻译。")
PRIORITY = (" 可选 priority 默认 3。数字越小越优先，同级按原始入队顺序启动。"
            "可在整话安全边界抢占低优先级异步整话。只在 queued 时允许修改。")
OPS = {
    ("post", "/translate/single"): (SYNC, "翻译单页", TRANSLATE_SINGLE + " 依次执行可选上色、可选放大、检测、识别、翻译、修复和排版。"),
    ("post", "/upscale"): (SYNC, "仅放大图片", SINGLE + " 按原图宽高判断是否放大，不调用 OCR 或翻译服务。"),
    ("post", "/translate/batch"): (SYNC, "翻译整话并下载 ZIP", BATCH),
    ("post", "/translate/jobs/single"): (ASYNC, "提交单页翻译", TRANSLATE_SINGLE + PRIORITY),
    ("post", "/translate/jobs/batch"): (ASYNC, "提交整话翻译", BATCH + PRIORITY +
                                    " 逐页处理每页检查，三核并行每轮最多 3 页后检查。暂停保留进度并自动恢复。"),
    ("get", "/translate/jobs"): (MANAGE, "列出异步任务", "按提交时间倒序列出所有客户端的异步任务，不含同步接口和原版 Web 任务。"),
    ("get", "/translate/jobs/{id}"): (MANAGE, "查询进度", "建议每 2 秒查询一次。paused 表示任务让出设备，保留 stage 和页数，继续轮询相同 id。completed 可下载，failed 和 cancelled 已结束。"),
    ("get", "/translate/jobs/{id}/result"): (MANAGE, "下载结果", "单页返回译图，无译文时返回已启用的上色图或原图，整话返回 ZIP。过期前可重复下载。"),
    ("patch", "/translate/jobs/{id}/priority"): (MANAGE, "修改排队优先级", "仅 queued 任务可改。数字越小越优先，同级保留原始入队顺序。返回更新后的任务。"),
    ("post", "/translate/jobs/{id}/cancel"): (MANAGE, "取消任务", "排队任务直接取消，正在执行的任务在后续进度检查点停止。请轮询至 cancelled。"),
    ("delete", "/translate/jobs/{id}"): (MANAGE, "删除任务和结果", "仅可删除已结束的任务。删除后无法恢复。"),
}
JOB = {"type": "object", "required": ["id", "kind", "status", "stage", "pages_completed", "pages_total",
                                      "queue_position", "priority", "preempted", "elapsed_seconds"], "properties": {
    "id": {"type": "string", "example": "c452fb07eabb49fe99e87c4e27241e63"},
    "kind": {"type": "string", "enum": ["single", "batch"]},
    "status": {"type": "string", "enum": ["queued", "running", "paused", "cancelling", "completed", "failed", "cancelled"]},
    "stage": {"type": "string", "description": "当前处理阶段或任务状态。单页 waiting_render 表示译文已返回，等待合成。单页同级交接时 stage=paused，status 仍为 running。被高优先级任务抢占时 status=paused，保留原阶段。", "example": "queued"},
    "pages_completed": {"type": "integer", "description": "已合成页数", "example": 0},
    "pages_total": {"type": "integer", "description": "总页数", "example": 1},
    "priority": {"type": "integer", "minimum": 0, "maximum": 3, "default": 3},
    "preempted": {"type": "boolean", "description": "仅 status=paused 时为 true，恢复后为 false"},
    "queue_position": {"type": "integer", "description": "仅异步队列，从 1 开始，非排队时为 0", "example": 1},
    "elapsed_seconds": {"type": "number", "description": "从提交开始计时，含排队和暂停时间", "example": 0.01},
}}
JOB_REF = {"$ref": "#/components/schemas/TranslationJob"}
IMAGES = ("image/png", "image/jpeg", "image/webp")
ZIP = ("application/zip",)


def binary(types, description, headers=None):
    return {"description": description, "headers": headers or {},
            "content": {t: {"schema": {"type": "string", "format": "binary"}} for t in types}}


def document(schema, method, path, meta):
    group, title, description = meta
    op = schema["paths"][path][method]
    op.update(tags=[group], summary=title, description=description)
    responses = op["responses"]
    errors = {}
    if "multipart/form-data" in op.get("requestBody", {}).get("content", {}):
        ref = op["requestBody"]["content"]["multipart/form-data"]["schema"]["$ref"]
        body = schema["components"]["schemas"][ref.split("/")[-1]]
        fields = body["properties"]
        if "colorizer" in fields:
            field = fields["colorizer"]
            field.update(next(x for x in field.pop("anyOf") if x["type"] != "null"))
            op["description"] += " MC2 在放大前上色，缺少模型返回 422。开启后整话逐页处理，分组翻译不变。"
        if "priority" in fields:
            fields["priority"]["description"] = "0 当前阅读页，1 阅读预载，2 阅读触发整话补齐，3 手动或下载后翻译（默认）。同级按原始入队顺序启动。"
        if "images" in fields:
            # Swagger UI needs concrete file types to render optional multipart controls.
            for field in fields.values():
                if "anyOf" in field:
                    field.update(next(x for x in field.pop("anyOf") if x["type"] != "null"))
            fields["images"]["description"] = "多张图片，与 archive 二选一"
            fields["archive"]["description"] = "单个 ZIP 或 CBZ，与 images 二选一"
            fields["batch_limit"]["description"] = "每次合并翻译的页数上限，取客户端和服务端较小值。服务端默认 18，不限制上传总页数。"
            body["oneOf"] = [{"required": ["images"]}, {"required": ["archive"]}]
            errors["429"] = "已有同步整话任务正在处理"
        else:
            fields["image"]["description"] = SINGLE
        errors.update({"413": "上传或图片尺寸超限", "415": "图片或压缩包无效", "422": "请求参数或翻译配置不符合要求"})
    if group == SYNC:
        headers = {"X-Elapsed-Ms": {"schema": {"type": "integer"}, "description": "处理耗时（毫秒）"}}
        if path.endswith("/batch"):
            errors["500"] = "整话处理失败，请检查图片、模型和放大尺寸"
            for key, label in [("Page-Count", "总页数"), ("Batch-Limit", "实际分组上限"), ("Batch-Count", "组数"),
                               ("Region-Count", "文本区域数"), ("Translation-Requests", "翻译请求数")]:
                headers["X-" + key] = {"schema": {"type": "integer"}, "description": label}
            headers["X-Page-Mode"] = {"schema": {"type": "string", "enum": ["serial", "parallel"]}}
            responses["200"] = binary(ZIP, "按页序排列的 PNG 图片压缩包", headers)
        else:
            values = (["upscaled", "skipped-size"] if path == "/upscale" else
                      ["translated", "colorized", "not-configured", "no-text", "unchanged"])
            headers["X-Suwayomi-Result"] = {"schema": {"type": "string", "enum": values + ["fallback"]},
                                            "description": "translated、colorized 或 upscaled 表示已转换，其余返回原图。"}
            responses["200"] = binary(IMAGES, "成功转换为 PNG，跳过或处理异常时返回原图。请检查响应头。", headers)
    else:
        result = JOB_REF
        if group == ASYNC:
            errors["429"] = "异步任务已满，最多同时接收 11 个未结束任务"
        elif "{id}" in path:
            op["parameters"][0]["description"] = "提交任务时返回的 id"
            errors["404"] = "任务不存在、已被删除或已过期"
            if path.endswith("/result"):
                errors["409"] = "任务没有可下载的结果"
                responses["200"] = binary(IMAGES + ZIP, "单页图片或整话 ZIP")
                result = None
            elif method == "patch":
                errors["409"] = "只有排队中的任务可以修改优先级"
                errors["422"] = "priority 必须是 0 至 3 的整数"
            elif method == "delete":
                errors["409"] = "任务尚未结束"
                result = {"type": "object", "properties": {"deleted": {"type": "boolean", "example": True}}}
            elif method == "post":
                errors["409"] = "任务已经结束"
        else:
            result = {"type": "array", "items": JOB_REF}
        if result:
            responses["202" if group == ASYNC else "200"] = {
                "description": "已接收，保存 id 后即可断开连接" if group == ASYNC else title,
                "content": {"application/json": {"schema": result}}}
    for code, message in errors.items():
        error = {"type": "object", "properties": {"detail": {"type": "string"}}}
        if code == "422":
            error = {"oneOf": [error, {"$ref": "#/components/schemas/HTTPValidationError"}]}
        responses[code] = {"description": message, "content": {"application/json": {"schema": error}}}


def mount(app):
    @app.get(SCHEMA, include_in_schema=False)
    @lru_cache(maxsize=1)
    def specification():
        routes = [r for r in app.routes if any((m.lower(), r.path) in OPS for m in getattr(r, "methods", ()))]
        schema = get_openapi(
            title="Suwayomi API · RKNPU", version="1.2", routes=routes,
            description=("[服务设置](/settings/api) · [异步任务](/settings/jobs) · [完整 API](/docs)\n\n"
                         "前置代理可异步提交单页或整话，按 id 调整排队优先级、查询进度并下载结果。同步接口不接受优先级。"
                         "任务结束 60 分钟后清理，服务重启会清空任务。\n\n"
                         "调试会执行真实请求，可能调用付费翻译服务。仅在可信局域网使用，所有客户端共享异步任务。"))
        schema["components"]["schemas"]["TranslationJob"] = JOB
        for key, meta in OPS.items():
            document(schema, *key, meta)
        return schema

    @app.get("/suwayomi/docs", include_in_schema=False)
    async def docs():
        return get_swagger_ui_html(
            openapi_url=SCHEMA, title="Suwayomi API · RKNPU",
            swagger_ui_parameters={"validatorUrl": None, "displayRequestDuration": True,
                                   "filter": True, "defaultModelsExpandDepth": -1})
