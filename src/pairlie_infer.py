import os
import sys
from typing import Tuple
import numpy as np
import torch


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from models.pairlie.net import net as PairLIENet


def load_pairlie_model(
    weights_path: str = "models/pairlie/PairLIE.pth",
) -> Tuple[PairLIENet, torch.device]:

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PairLIENet().to(device)

    full_weights_path = (
        weights_path
        if os.path.isabs(weights_path)
        else os.path.join(ROOT_DIR, weights_path)
    )
    checkpoint = torch.load(full_weights_path, map_location=device, weights_only=True)


    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    cleaned_state_dict = {
        k.replace("module.", ""): v for k, v in state_dict.items()
    }

    model.load_state_dict(cleaned_state_dict)
    model.eval()
    return model, device


def enhance_with_pairlie(
    rgb_img: np.ndarray,
    model: PairLIENet,
    device: torch.device,
) -> np.ndarray:

    # (H, W, C) [0, 255] -> (1, C, H, W) [0.0, 1.0]
    img_float = rgb_img.astype(np.float32) / 255.0
    input_tensor = torch.from_numpy(img_float).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        _, reflectance, _ = model(input_tensor)

    # (1, C, H, W) -> (H, W, C) [0, 255] uint8
    out_np = reflectance.squeeze(0).permute(1, 2, 0).cpu().numpy()
    out_uint8 = np.clip(out_np * 255.0, 0, 255).astype(np.uint8)
    return out_uint8