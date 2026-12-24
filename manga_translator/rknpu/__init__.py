"""Optional Rockchip inference. Importing this package does not open an NPU."""
import os


def worker_only():
    return os.getenv("MANGA_RKNPU_WORKER") == "1"


def enabled():
    return os.getenv("MANGA_RKNPU") == "1"
