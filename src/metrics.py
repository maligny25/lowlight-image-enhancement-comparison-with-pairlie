import time
from typing import Callable, Dict, Optional, Tuple
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_quality_metrics(
    pred_rgb: np.ndarray,
    gt_rgb: Optional[np.ndarray],
) -> Dict[str, Optional[float]]:

    if gt_rgb is None:
        return {"psnr": None, "ssim": None}

    if pred_rgb.shape[:2] != gt_rgb.shape[:2]:
        gt_rgb = cv2.resize(
            gt_rgb,
            (pred_rgb.shape[1], pred_rgb.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    psnr_val = peak_signal_noise_ratio(gt_rgb, pred_rgb, data_range=255)
    ssim_val = structural_similarity(
        gt_rgb,
        pred_rgb,
        channel_axis=-1,
        data_range=255,
    )
    return {
        "psnr": round(float(psnr_val), 2),
        "ssim": round(float(ssim_val), 4),
    }


def measure_inference(
    func: Callable[..., np.ndarray],
    *args,
    **kwargs,
) -> Tuple[np.ndarray, float]:

    start_time = time.perf_counter()
    output_img = func(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return output_img, round(elapsed_ms, 2)