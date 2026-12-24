import colorama
from dotenv import load_dotenv

colorama.init(autoreset=True)
load_dotenv()

# The inference-only container has no translation providers or renderer.
from .rknpu import worker_only as _worker_only
import os
if not _worker_only() or os.getenv("MANGA_RKNPU_SERVER") == "1":
    from .manga_translator import *
