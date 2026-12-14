import cv2
import numpy as np


def apply_ghe(rgb_img: np.ndarray) -> np.ndarray:

    lab = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    l_eq = cv2.equalizeHist(l_channel)

    merged_lab = cv2.merge((l_eq, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)


def apply_clahe(
    rgb_img: np.ndarray,
    clip_limit: float = 2.0,
    tile_size: int = 8,
) -> np.ndarray:

    lab = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_size), int(tile_size)),
    )
    l_clahe = clahe.apply(l_channel)

    merged_lab = cv2.merge((l_clahe, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)


def apply_bilateral_clahe(
    rgb_img: np.ndarray,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
    clip_limit: float = 2.0,
    tile_size: int = 8,
) -> np.ndarray:

    denoised_rgb = cv2.bilateralFilter(
        rgb_img,
        d=int(d),
        sigmaColor=float(sigma_color),
        sigmaSpace=float(sigma_space),
    )
    return apply_clahe(denoised_rgb, clip_limit=clip_limit, tile_size=tile_size)