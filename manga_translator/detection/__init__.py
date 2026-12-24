import numpy as np

from ..rknpu import enabled, worker_only
from .default import DefaultDetector, RockchipDefaultDetector
from .common import CommonDetector, OfflineDetector
from ..config import Detector

DETECTORS = {
    Detector.default: RockchipDefaultDetector if enabled() else DefaultDetector,
}
if not worker_only():
    from .dbnet_convnext import DBConvNextDetector
    from .ctd import ComicTextDetector
    from .craft import CRAFTDetector
    from .paddle_rust import PaddleDetector
    from .none import NoneDetector

    DETECTORS.update({
        Detector.dbconvnext: DBConvNextDetector,
        Detector.ctd: ComicTextDetector,
        Detector.craft: CRAFTDetector,
        Detector.paddle: PaddleDetector,
        Detector.none: NoneDetector,
    })
if enabled() and worker_only():
    from .rockchip_ctd import RockchipCTD
    from .rockchip_text import RockchipCraft, RockchipPaddle
    from .none import NoneDetector
    DETECTORS.update({Detector.craft: RockchipCraft, Detector.paddle: RockchipPaddle,
                      Detector.none: NoneDetector})
    DETECTORS[Detector.ctd] = RockchipCTD

detector_cache = {}

def get_detector(key: Detector, *args, **kwargs) -> CommonDetector:
    if key not in DETECTORS:
        raise ValueError(f'Could not find detector for: "{key}". Choose from the following: %s' % ','.join(DETECTORS))
    if not detector_cache.get(key):
        detector = DETECTORS[key]
        detector_cache[key] = detector(*args, **kwargs)
    return detector_cache[key]

async def prepare(detector_key: Detector):
    detector = get_detector(detector_key)
    if isinstance(detector, OfflineDetector):
        await detector.download()

async def dispatch(detector_key: Detector, image: np.ndarray, detect_size: int, text_threshold: float, box_threshold: float, unclip_ratio: float,
                   invert: bool, gamma_correct: bool, rotate: bool, auto_rotate: bool = False, device: str = 'cpu', verbose: bool = False):
    detector = get_detector(detector_key)
    if isinstance(detector, OfflineDetector):
        await detector.load(device)
    return await detector.detect(image, detect_size, text_threshold, box_threshold, unclip_ratio, invert, gamma_correct, rotate, auto_rotate, verbose)

async def unload(detector_key: Detector):
    detector_cache.pop(detector_key, None)
