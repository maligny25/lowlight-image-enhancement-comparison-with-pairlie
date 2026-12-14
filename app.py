import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.classical import apply_bilateral_clahe, apply_clahe, apply_ghe
from src.metrics import compute_quality_metrics, measure_inference
from src.pairlie_infer import enhance_with_pairlie, load_pairlie_model

st.set_page_config(
    page_title="Low-Light Enhancement: PairLIE vs Classical",
    layout="wide",
)

# Persistent parameter store (decoupled from transient widget keys)
DEFAULTS = {
    "clahe_clip": 2.5,
    "clahe_tile": 8,
    "bilat_clip": 2.5,
    "bilat_sigma_c": 75,
    "bilat_sigma_s": 75,
    "hybrid_post_clip": 1.5,
    "hybrid_post_tile": 8,
    "hybrid_pre_clip": 1.5,
    "hybrid_pre_tile": 8,
}

if "params" not in st.session_state:
    st.session_state["params"] = DEFAULTS.copy()


def sync_param(param_name: str, widget_key: str):
    st.session_state["params"][param_name] = st.session_state[widget_key]


def reset_filter_defaults():
    st.session_state["params"] = DEFAULTS.copy()
    for k, v in DEFAULTS.items():
        w_key = f"w_{k}"
        if w_key in st.session_state:
            st.session_state[w_key] = v


@st.cache_resource
def get_model():
    return load_pairlie_model("models/pairlie/PairLIE.pth")


def resize_if_large(rgb_img: np.ndarray, max_side: int = 800) -> np.ndarray:
    h, w = rgb_img.shape[:2]
    if max(h, w) <= max_side:
        return rgb_img
    scale = max_side / float(max(h, w))
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(rgb_img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def pil_to_rgb_np(uploaded_file) -> np.ndarray:
    image = Image.open(uploaded_file).convert("RGB")
    return resize_if_large(np.array(image))


def render_metrics(metrics_dict: dict, latency_ms: float):
    m1, m2, m3 = st.columns(3)
    psnr_text = f"{metrics_dict['psnr']} dB" if metrics_dict["psnr"] is not None else "N/A"
    ssim_text = f"{metrics_dict['ssim']}" if metrics_dict["ssim"] is not None else "N/A"
    m1.metric("PSNR", psnr_text)
    m2.metric("SSIM", ssim_text)
    m3.metric("Latency", f"{latency_ms} ms")


st.markdown(
    "<h1 style='text-align: center;'>Low-Light Image Enhancement Benchmark</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align: center; color: gray;'>PairLIE (CVPR 2023) vs. Classical Spatial & Histogram Filtering</p>",
    unsafe_allow_html=True,
)

# Square styling for the reset icon button
st.markdown(
    """
    <style>
    div[data-testid="stButton"] > button[kind="secondary"] {
        width: 38px;
        height: 38px;
        padding: 0;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

model, device = get_model()

source_mode = st.radio(
    "Select Image Source:",
    ["LOL Test Dataset (15 Scenes)", "Upload Custom Image"],
    horizontal=True,
)

low_img = None
gt_img = None

if source_mode == "LOL Test Dataset (15 Scenes)":
    low_dir = "data/test/low"
    high_dir = "data/test/high"
    files = sorted(
        [f for f in os.listdir(low_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))],
        key=lambda x: int(os.path.splitext(x)[0]) if os.path.splitext(x)[0].isdigit() else x,
    )
    selected_file = st.selectbox("Select Test Image:", files)

    low_bgr = cv2.imread(os.path.join(low_dir, selected_file))
    low_img = cv2.cvtColor(low_bgr, cv2.COLOR_BGR2RGB)

    gt_path = os.path.join(high_dir, selected_file)
    if os.path.exists(gt_path):
        gt_img = cv2.cvtColor(cv2.imread(gt_path), cv2.COLOR_BGR2RGB)
else:
    low_file = st.file_uploader(
        "Upload a Low-Light Image:",
        type=["png", "jpg", "jpeg"],
    )
    if low_file is not None:
        low_img = pil_to_rgb_np(low_file)

if low_img is None:
    st.info("Please upload a low-light image above to begin.")
    st.stop()

if gt_img is not None:
    top_c1, top_c2 = st.columns(2)
    with top_c1:
        st.image(
            low_img,
            caption=f"Original Low-Light Input ({low_img.shape[1]}x{low_img.shape[0]})",
            use_container_width=True,
        )
    with top_c2:
        st.image(
            gt_img,
            caption="Normal-Light Reference (Ground Truth)",
            use_container_width=True,
        )
else:
    _, center_col, _ = st.columns([1, 2, 1])
    with center_col:
        st.image(
            low_img,
            caption=f"Original Low-Light Input ({low_img.shape[1]}x{low_img.shape[0]})",
            use_container_width=True,
        )

st.divider()

ctrl_left, ctrl_right = st.columns(2)

with ctrl_left:
    st.markdown(
        "<h3 style='text-align: center;'>PairLIE (Unsupervised Retinex)</h3>",
        unsafe_allow_html=True,
    )
    st.info(
        f"**Architecture:** N-Net (Denoising) + L-Net (Illumination) + R-Net (Reflectance)  \n"
        f"**Inference Device:** `{str(device).upper()}` | **Weights:** Pre-trained on LOL (Fixed Parameters)"
    )

with ctrl_right:
    st.markdown(
        "<h3 style='text-align: center;'>Classical & Hybrid Methods</h3>",
        unsafe_allow_html=True,
    )
    sel_col, reset_col = st.columns([11, 1], vertical_alignment="bottom")
    with sel_col:
        method = st.selectbox(
            "Select Method:",
            [
                "Bilateral Filter + CLAHE",
                "CLAHE",
                "Global Histogram Equalization (GHE)",
                "PairLIE -> CLAHE (Hybrid Post)",
                "CLAHE -> PairLIE (Hybrid Pre)",
            ],
        )
    with reset_col:
        st.button(
            "↻",
            key="reset_filters_btn",
            help="Reset filter parameters to defaults",
            on_click=reset_filter_defaults,
        )

    p = st.session_state["params"]

    if method == "CLAHE":
        c1, c2 = st.columns(2)
        c1.slider(
            "Clip Limit",
            1.0,
            10.0,
            value=p["clahe_clip"],
            step=0.5,
            key="w_clahe_clip",
            on_change=sync_param,
            args=("clahe_clip", "w_clahe_clip"),
        )
        c2.slider(
            "Tile Grid Size",
            4,
            16,
            value=p["clahe_tile"],
            step=2,
            key="w_clahe_tile",
            on_change=sync_param,
            args=("clahe_tile", "w_clahe_tile"),
        )
    elif method == "Bilateral Filter + CLAHE":
        c1, c2, c3 = st.columns(3)
        c1.slider(
            "Clip Limit",
            1.0,
            10.0,
            value=p["bilat_clip"],
            step=0.5,
            key="w_bilat_clip",
            on_change=sync_param,
            args=("bilat_clip", "w_bilat_clip"),
        )
        c2.slider(
            "Sigma Color",
            10,
            150,
            value=p["bilat_sigma_c"],
            step=5,
            key="w_bilat_sigma_c",
            on_change=sync_param,
            args=("bilat_sigma_c", "w_bilat_sigma_c"),
        )
        c3.slider(
            "Sigma Space",
            10,
            150,
            value=p["bilat_sigma_s"],
            step=5,
            key="w_bilat_sigma_s",
            on_change=sync_param,
            args=("bilat_sigma_s", "w_bilat_sigma_s"),
        )
    elif method == "PairLIE -> CLAHE (Hybrid Post)":
        c1, c2 = st.columns(2)
        c1.slider(
            "Clip Limit",
            1.0,
            6.0,
            value=p["hybrid_post_clip"],
            step=0.5,
            key="w_hybrid_post_clip",
            on_change=sync_param,
            args=("hybrid_post_clip", "w_hybrid_post_clip"),
        )
        c2.slider(
            "Tile Grid Size",
            4,
            16,
            value=p["hybrid_post_tile"],
            step=2,
            key="w_hybrid_post_tile",
            on_change=sync_param,
            args=("hybrid_post_tile", "w_hybrid_post_tile"),
        )
    elif method == "CLAHE -> PairLIE (Hybrid Pre)":
        c1, c2 = st.columns(2)
        c1.slider(
            "Clip Limit",
            1.0,
            6.0,
            value=p["hybrid_pre_clip"],
            step=0.5,
            key="w_hybrid_pre_clip",
            on_change=sync_param,
            args=("hybrid_pre_clip", "w_hybrid_pre_clip"),
        )
        c2.slider(
            "Tile Grid Size",
            4,
            16,
            value=p["hybrid_pre_tile"],
            step=2,
            key="w_hybrid_pre_tile",
            on_change=sync_param,
            args=("hybrid_pre_tile", "w_hybrid_pre_tile"),
        )

# Evaluate all pipelines using persistent params dictionary
params = st.session_state["params"]

pairlie_out, pairlie_ms = measure_inference(enhance_with_pairlie, low_img, model, device)
ghe_out, ghe_ms = measure_inference(apply_ghe, low_img)
clahe_out, clahe_ms = measure_inference(
    apply_clahe,
    low_img,
    clip_limit=params["clahe_clip"],
    tile_size=params["clahe_tile"],
)
bilat_out, bilat_ms = measure_inference(
    apply_bilateral_clahe,
    low_img,
    sigma_color=params["bilat_sigma_c"],
    sigma_space=params["bilat_sigma_s"],
    clip_limit=params["bilat_clip"],
)


def run_hybrid_post(img):
    p_out = enhance_with_pairlie(img, model, device)
    return apply_clahe(
        p_out,
        clip_limit=params["hybrid_post_clip"],
        tile_size=params["hybrid_post_tile"],
    )


def run_hybrid_pre(img):
    c_out = apply_clahe(
        img,
        clip_limit=params["hybrid_pre_clip"],
        tile_size=params["hybrid_pre_tile"],
    )
    return enhance_with_pairlie(c_out, model, device)


hybrid_post_out, hybrid_post_ms = measure_inference(run_hybrid_post, low_img)
hybrid_pre_out, hybrid_pre_ms = measure_inference(run_hybrid_pre, low_img)

all_results = [
    ("PairLIE (Retinex R)", "Pre-trained (LOL)", pairlie_out, pairlie_ms),
    ("Global Histogram Equalization (GHE)", "Global CDF (LAB L)", ghe_out, ghe_ms),
    (
        "CLAHE",
        f"clip={params['clahe_clip']}, tile={params['clahe_tile']}x{params['clahe_tile']}",
        clahe_out,
        clahe_ms,
    ),
    (
        "Bilateral Filter + CLAHE",
        f"clip={params['bilat_clip']}, σ_c={params['bilat_sigma_c']}, σ_s={params['bilat_sigma_s']}",
        bilat_out,
        bilat_ms,
    ),
    (
        "PairLIE -> CLAHE (Hybrid Post)",
        f"clip={params['hybrid_post_clip']}, tile={params['hybrid_post_tile']}x{params['hybrid_post_tile']}",
        hybrid_post_out,
        hybrid_post_ms,
    ),
    (
        "CLAHE -> PairLIE (Hybrid Pre)",
        f"clip={params['hybrid_pre_clip']}, tile={params['hybrid_pre_tile']}x{params['hybrid_pre_tile']}",
        hybrid_pre_out,
        hybrid_pre_ms,
    ),
]

results_by_name = {name: (img_out, ms) for name, _, img_out, ms in all_results}
classical_out, classical_ms = results_by_name[method]

pairlie_metrics = compute_quality_metrics(pairlie_out, gt_img)
classical_metrics = compute_quality_metrics(classical_out, gt_img)

img_left, img_right = st.columns(2)

with img_left:
    st.image(pairlie_out, caption="PairLIE Output (Reflectance R)", use_container_width=True)
    render_metrics(pairlie_metrics, pairlie_ms)

with img_right:
    st.image(classical_out, caption=f"{method} Output", use_container_width=True)
    render_metrics(classical_metrics, classical_ms)

st.divider()
st.subheader("All Methods Benchmark Comparison")

table_rows = []
for name, params_str, img_out, ms in all_results:
    m = compute_quality_metrics(img_out, gt_img)
    table_rows.append(
        {
            "Method": name,
            "Parameters": params_str,
            "PSNR (dB)": f"{m['psnr']:.2f}" if m["psnr"] is not None else "N/A",
            "SSIM": f"{m['ssim']:.4f}" if m["ssim"] is not None else "N/A",
            "Latency (ms)": f"{ms:.2f}",
        }
    )

comparison_df = pd.DataFrame(table_rows)
st.dataframe(comparison_df, use_container_width=True, hide_index=True)