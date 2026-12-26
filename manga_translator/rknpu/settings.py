"""Local operator settings. Persist only in the private bind mount."""
from contextvars import ContextVar
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
from urllib.parse import urlsplit

PATH = Path(os.environ.get("RKNPU_SETTINGS_DIR", "/config")) / "settings.json"
current = ContextVar("board_settings", default=None)
DUAL = ["single", "fused"]
ALL = ["single", "fused", "parallel"]
# name, stage, modes, recommended, evidence
SPECS = {
    "upscale/cunet": ("waifu2x CUnet ×2", "图像放大", ALL, "parallel", "22.jpg 并行 1.05s，融合 1.87s"),
    "upscale/manga": ("MangaJaNai ×2", "图像放大", ALL, "parallel", "22.jpg 并行 6.82s，融合 9.8s"),
    "upscale/real": ("Real-ESRGAN x2plus ×2", "图像放大", ALL, "parallel", "22.jpg 并行 7.21s，融合 9.56s"),
    "upscale/video": ("AnimeVideo-v3 ×4", "图像放大", ALL, "parallel", "22.jpg 并行 1.05s，融合 1.82s"),
    "upscale/sr": ("4xESRGAN ×4", "图像放大", ALL, "parallel", "22.jpg 并行 26.36s，融合 40.39s"),
    "mc2_320": ("Manga Colorization v2", "漫画上色", DUAL, "fused", "整页上色，单页三核融合。"),
    "default": ("DBNet / ResNet-34", "文字检测", ALL, "fused", "高清版 22.jpg 检测单核 4.35s，融合 3.59s。单图常只有一块"),
    "ctd": ("CTD", "文字检测", ALL, "parallel", "五页并行 2.55s，融合 4.93s"),
    "paddle": ("PaddleOCR", "文字检测", ["single", "parallel"], "parallel", "五页并行 3.26s，单核 7.02s。融合曾导致 NPU 挂起"),
    "craft": ("CRAFT", "文字检测", ALL, "fused", "五页融合 2.46s，并行 8.38s"),
    "ocr32": ("OCR 32px", "识别特征", ALL, "parallel", "五页并行 18.92s，融合 24.52s"),
    "ocr48": ("OCR 48px", "识别特征", ALL, "parallel", "五页并行 42.96s，融合 58.29s"),
    "ctc": ("OCR 48px CTC", "识别特征", ALL, "parallel", "五页并行 7.57s，融合 8.72s"),
    "decoder": ("OCR 32 / 48 投影", "识别解码", ALL, "fused", "注意力与束搜索使用 CPU。单页投影按行分块，常仅一块。跨页回放最快，单页推荐融合。"),
    "aot": ("AOT", "图像修复", ALL, "parallel", "五页并行 31.42s，融合 52.01s"),
    "packed256": ("LaMa MPE", "图像修复", ALL, "parallel", "融合与并行均通过五页逐像素校验。"),
    "balanced256": ("LaMa Large", "图像修复", ALL, "parallel", "融合与并行均通过五页逐像素校验。"),
    "sd/ready-tag": ("WD Tagger", "SD 标签", DUAL, "fused", "每页只有一次调用，仅跨页基准能三核并行。"),
    "sd/clip": ("CLIP", "SD 提示编码", ALL, "fused", "单页只有正负两个提示，页内并行最多使用两个核心。"),
    "sd/sdenc": ("VAE Encoder", "SD 编码", ["cpu", *ALL], "fused", "单页编码原图与遮罩图，并行最多使用两个核心。"),
    "sd/unet": ("UNet × 26", "SD 去噪", DUAL, "fused", "融合 24.54s/页。并行基准为跨页，当前串行调度单图"),
    "sd/sddec": ("VAE Decoder", "SD 解码", ["cpu", *DUAL], "fused", "每页只有一次调用，仅跨页基准能三核并行。"),
}
# Compatible text services share a transport, never credentials.
CHAT = {
    "custom_openai": ("OpenAI 兼容接口", "CUSTOM_OPENAI", "", ""),
    "chatgpt": ("OpenAI / ChatGPT", "OPENAI", "https://api.openai.com/v1", ""),
    "deepseek": ("DeepSeek", "DEEPSEEK", "https://api.deepseek.com", "deepseek-chat"),
    "groq": ("Groq", "GROQ", "https://api.groq.com/openai/v1", "openai/gpt-oss-20b"),
    "gemini": ("Google Gemini", "GEMINI", "https://generativelanguage.googleapis.com/v1beta/openai", ""),
    "atlascloud": ("AtlasCloud", "ATLASCLOUD", "https://api.atlascloud.ai/v1", ""),
    "api_route": ("API Route", "API_ROUTE", "https://global.api-route.com/v1", ""),
    "together": ("Together AI", "TOGETHER", "https://api.together.ai/v1", ""),
    "sakura": ("Sakura · 兼容接口", "SAKURA", "", "sukinishiro"),
}
LABELS = {k: entry[0] for k, entry in CHAT.items()}
LABELS.update(youdao="有道翻译", baidu="百度翻译", deepl="DeepL · Free / Pro", caiyun="彩云小译")
ENV = {
    name: {"base": prefix + "_API_BASE", "model": prefix + "_MODEL", "key": prefix + "_API_KEY"}
    for name, (_, prefix, _, _) in CHAT.items()
}
ENV["together"]["model"] = "TOGETHER_VL_MODEL"
ENV.update(youdao={"id": "YOUDAO_APP_KEY", "key": "YOUDAO_SECRET_KEY"},
           baidu={"id": "BAIDU_APP_ID", "key": "BAIDU_SECRET_KEY"},
           deepl={"key": "DEEPL_AUTH_KEY"}, caiyun={"key": "CAIYUN_TOKEN"})


def read():
    data = (json.loads(PATH.read_text(encoding="utf8")) if PATH.exists() else
            {"providers": {}, "proxy": "", "modes": {}, "version": 0})
    for key, spec in SPECS.items():
        data["modes"].setdefault(key, spec[3])
    for name, fields in ENV.items():
        provider = data["providers"].setdefault(name, {})
        provider.setdefault("proxy", False)
        _, _, base, model = CHAT.get(name, ("", "", "", ""))
        for field, variable in fields.items():
            provider.setdefault(field, os.getenv(variable, {"base": base, "model": model}.get(field, "")))
    return data


def configured(data, name):
    return all(data["providers"][name].get(k) for k in ENV[name] if (name, k) != ("sakura", "key"))


def samples():
    return [name for name in ("00.jpg", "08.jpg", "18.jpg", "22.jpg", "30.jpg")
            if (Path("/samples") / name).is_file()]


def available_models():
    from .runtime import models
    from .diffusion import FILES
    from .lama import WEIGHTS
    artifacts = {"mc2": "mc2_320", "ctd": "ctd", "craft": "craft", "paddle": "paddle",
                 **{"lama_" + k: v for k, v in WEIGHTS.items()}}
    result = [key for key, stem in artifacts.items() if (models() / (stem + ".rknn")).is_file()]
    if all((models() / "sd" / name).is_file() for name in FILES):
        result.append("sd")
    return result


def public(data):
    out = deepcopy(data)
    for p, fields in out["providers"].items():
        fields["configured"] = configured(data, p)
        fields["hasKey"] = bool(fields.pop("key"))
    from .upscale import available
    from . import suwayomi
    out["suwayomi"] = suwayomi.public(data)
    out["labels"] = LABELS
    out["fields"] = ENV
    out["upscalers"] = available()
    out["available"] = available_models()
    out["specs"] = SPECS
    out["samples"] = samples()
    reference = Path(__file__).with_name("benchmarks.json")
    out["benchmarks"] = json.loads(reference.read_text(encoding="utf8")) if reference.exists() else {}
    return out


def validate_url(value):
    if not value:
        return
    u = urlsplit(value)
    if (u.scheme not in ("http", "https") or not u.hostname or u.username is not None
            or u.query or u.fragment or u.port == 0 or any(c.isspace() for c in value)):
        raise ValueError("请使用不带账号、查询参数的 HTTP 或 HTTPS 地址")


def validate_modes(modes):
    if not isinstance(modes, dict) or any(k not in SPECS or v not in SPECS[k][2] for k, v in modes.items()):
        raise ValueError("此模型不支持选定的核心模式")


def update(payload):
    data = read()
    if payload.get("version") != data["version"]:
        raise ValueError("设置已变更，请刷新后再保存")
    if "suwayomi" in payload:
        from .suwayomi import validate_profile
        data["suwayomi"] = validate_profile(payload["suwayomi"])
    if "modes" in payload:
        validate_modes(payload["modes"])
        data["modes"].update(payload["modes"])
    if "providers" in payload:
        proxy = payload["proxy"].strip()
        validate_url(proxy)
        data["proxy"] = proxy
        for name, patch in payload["providers"].items():
            fields = data["providers"][name]
            if (fields.get("key") and "base" in patch and patch["base"].strip() != fields.get("base")
                    and not patch.get("clear") and not patch.get("key", "").strip()):
                raise ValueError("请在更改接口地址时重新输入该服务的密钥，或勾选清除密钥")
            for key in ENV[name]:
                if key in patch and (key != "key" or patch[key].strip()):
                    fields[key] = patch[key].strip()
            if patch.get("clear"):
                fields["key"] = ""
            if any(c in fields["key"] for c in ("\r", "\n")):
                raise ValueError("请检查密钥格式")
            if "base" in fields:
                validate_url(fields["base"])
            fields["proxy"] = patch["proxy"] is True
            if fields["proxy"] and not proxy:
                raise ValueError("请填写代理地址或取消代理勾选")
    data["version"] += 1
    PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=PATH.parent, mode="w", delete=False, encoding="utf8") as tmp:
        json.dump(data, tmp)
    os.replace(tmp.name, PATH)
    return public(data)


def connection(name):
    data = current.get()
    if data is None:
        return None
    fields = data["providers"][name]
    if not configured(data, name):
        raise ValueError("翻译服务未配置完整")
    return {**fields, "proxy": data["proxy"] if fields["proxy"] else None}


def group(name):
    if name.startswith("default_"):
        return "default"
    if name.startswith("sd/mmunet"):
        return "sd/unet"
    if name.startswith(("ocr32", "ocr48", "ctc")):
        return "decoder" if name.endswith("kv") or name[5:6] == "d" else name.split("_")[0]
    return name


def mode(name):
    data = current.get()
    if not data:
        return None
    key = group(name)
    value = data["modes"].get(key, "single")
    validate_modes({key: value})
    return value


def cores(name, count):
    if mode(name) == "parallel":
        return [1, 2, 4][:count]
    return [None]
