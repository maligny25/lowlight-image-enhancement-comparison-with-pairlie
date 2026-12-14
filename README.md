# Low-Light Image Enhancement Comparison with PairLIE

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://lowlight-image-enhancement-comparison-with-pairlie.streamlit.app)

A comparative digital image processing benchmark evaluating the unsupervised Retinex-based deep learning framework **PairLIE (CVPR 2023)** against classical spatial and histogram-based enhancement techniques on the **LOL (Low-Light)** test dataset, accompanied by an interactive **Streamlit** web application.

**Live Interactive Demo:** [lowlight-image-enhancement-comparison-with-pairlie.streamlit.app](https://lowlight-image-enhancement-comparison-with-pairlie.streamlit.app)

Developed as an individual course project for **CEN 415 Image Processing (Fall 2026–2027)** at **Maltepe University, Faculty of Engineering and Natural Sciences**.

---

## Overview & Motivation

Low-light images suffer from severe photon deficiency, low signal-to-noise ratio (SNR), color distortion, and loss of structural detail. Classical histogram-based techniques redistribute pixel intensities rapidly but cannot infer missing global illumination maps, whereas supervised deep learning models require paired normal-light ground truth images during training.

This project investigates the trade-offs between **unsupervised physical Retinex decomposition** and **classical CIE LAB luminance-domain filtering** across both quantitative fidelity metrics and perceptual visual quality:

- **Quantitative Fidelity vs. Perceptual Structure:** Analyzing why PairLIE achieves the highest structural similarity (**SSIM**) by recovering natural global illumination, while Global Histogram Equalization (**GHE**) can score higher in pixel-wise **PSNR** yet introduce severe grain and color desaturation, and **CLAHE** preserves sharp local edge contrast despite remaining globally underexposed.
- **Hybrid Cascade Ablation:** Testing bidirectional combinations (`PairLIE -> CLAHE` and `CLAHE -> PairLIE`) to evaluate the Perception-Distortion trade-off and noise amplification behavior in homogeneous regions.
- **All-Methods Interactive Benchmarking:** Providing a device-agnostic (`CPU`/`CUDA`) Streamlit interface with live parameter tuning, instant parameter reset (`↻`), side-by-side visual comparison, and a unified benchmark table evaluating all 6 pipelines simultaneously across both the 15-scene LOL test corpus and custom single-image uploads.

---

## Implemented Methods

### 1. Unsupervised Deep Learning Baseline
- **PairLIE (Retinex Decomposition):** Decomposes a single low-light RGB input into noise-suppressed **Reflectance ($R$)** and **Illumination ($L$)** components via three lightweight sub-networks (`N-Net`, `L-Net`, and `R-Net`) using pre-trained LOL weights (`PairLIE.pth`). Although trained on paired low-light instances without normal-light ground truth, inference requires only a single low-light image.

### 2. Classical Spatial & Histogram Methods (CIE LAB Space)
To prevent hue and saturation shifts caused by independent RGB channel equalization, all classical methods convert the input image to the **CIE LAB** color space and operate strictly on the luminance channel ($L$) while preserving chrominance channels ($a, b$):
- **Global Histogram Equalization (GHE):** Applies global cumulative distribution function (CDF) mapping to the $L$ channel.
- **Contrast Limited Adaptive Histogram Equalization (CLAHE):** Divides the $L$ channel into local tiles (`tile_size`) and clips histogram peaks (`clip_limit`) to enhance local contrast without extreme global over-saturation.
- **Bilateral Filter + CLAHE:** Applies an edge-preserving spatial `cv2.bilateralFilter` (`sigmaColor`, `sigmaSpace`) prior to CLAHE to suppress high-frequency sensor noise in dark regions before contrast stretching.

### 3. Experimental Hybrid Pipelines (Ablation)
- **`PairLIE -> CLAHE` (Hybrid Post-Processing):** Enhances global illumination with PairLIE first, followed by mild local contrast refinement via CLAHE.
- **`CLAHE -> PairLIE` (Hybrid Pre-Processing):** Applies CLAHE prior to PairLIE inference to observe exposure saturation effects on a network trained on raw low-light distributions.

---

## Evaluation Metrics & Dataset

- **Dataset:** **LOL (Low-Light) Test Set** (`15` paired indoor/outdoor scenes in `data/test/low` and `data/test/high`), plus support for arbitrary user-uploaded images (`PNG`, `JPG`, `JPEG` — automatically resized to `max_side=800` for responsive inference).
- **Peak Signal-to-Noise Ratio (PSNR, dB):** Measures pixel-level reconstruction fidelity against the normal-light Ground Truth.
- **Structural Similarity Index (SSIM):** Evaluates luminance, contrast, and local structural correlation against the Ground Truth.
- **Inference Latency (ms):** Measures end-to-end execution runtime per frame using `time.perf_counter()`. *(Note: Cloud CPU execution latency on Streamlit Community Cloud is higher than local desktop benchmarks due to shared vCPU limits.)*

---

## Repository Structure

```text
lowlight-image-enhancement-comparison-with-pairlie/
├── data/
│   └── test/
│       ├── low/                 # LOL test low-light input images
│       └── high/                # LOL test normal-light ground truth references
├── models/
│   └── pairlie/
│       ├── net.py               # Third-party PairLIE network definition
│       └── PairLIE.pth          # Pre-trained PairLIE weights (LOL)
├── src/
│   ├── classical.py             # Original CIE LAB GHE, CLAHE, and Bilateral+CLAHE implementations
│   ├── metrics.py               # Original PSNR, SSIM, and latency measurement utilities
│   └── pairlie_infer.py         # Original device-agnostic PyTorch inference wrapper
├── app.py                       # Interactive Streamlit benchmarking application
├── requirements.txt             # Python dependencies (streamlit, opencv-python-headless, torch, pandas, etc.)
└── README.md
```

---

## Installation & Usage

### Option A: Online Live Demo (No Setup Required)
Access the deployed web application directly in your browser:  
👉 **[https://lowlight-image-enhancement-comparison-with-pairlie.streamlit.app](https://lowlight-image-enhancement-comparison-with-pairlie.streamlit.app)**

### Option B: Run Locally

#### 1. Clone the Repository
```bash
git clone https://github.com/maligny25/lowlight-image-enhancement-comparison-with-pairlie.git
cd lowlight-image-enhancement-comparison-with-pairlie
```

#### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

#### 3. Launch the Streamlit Application
```bash
streamlit run app.py
```

---

## Code Attribution & Academic Integrity

In accordance with the **CEN 415 Course Project Guidelines**, original contributions and third-party components are explicitly distinguished:

- **Third-Party Components (`models/pairlie/`):** The network architecture (`net.py`) and pre-trained weights (`PairLIE.pth`) are adapted from the official PairLIE repository ([zhenqifu/PairLIE](https://github.com/zhenqifu/PairLIE)) solely for academic reproduction and comparative benchmarking.
- **Original Implementation (`src/` & `app.py`):** All classical image processing pipelines (`src/classical.py`), quantitative evaluation and timing modules (`src/metrics.py`), device-independent PyTorch inference wrappers (`src/pairlie_infer.py`), hybrid ablation pipelines, and the interactive Streamlit interface (`app.py`) were implemented from scratch by the author.

---

## Reference & Citation

**IEEE Citation:**
> Z. Fu, Y. Yang, X. Tu, Y. Huang, X. Ding, and K.-K. Ma, "Learning a Simple Low-Light Image Enhancer From Paired Low-Light Instances," in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2023, pp. 22252–22261.

**BibTeX:**
```bibtex
@inproceedings{fu2023learning,
  title={Learning a Simple Low-Light Image Enhancer From Paired Low-Light Instances},
  author={Fu, Zhenqi and Yang, Yan and Tu, Xiaotong and Huang, Yue and Ding, Xinghao and Ma, Kai-Kuang},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={22252--22261},
  year={2023}
}
```