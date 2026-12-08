# Camera Color Alignment (PA-DCR)

Training-free, zero-artifact cross-camera & multi-focal color alignment (`1× Main ↔ 3.5× Telephoto` and `Sony A6400`), featuring **Photometric-Affine Decoupled Color Alignment (PA-DCR)** with **Leave-One-Out (LOO) Adaptive Gating**.

## Key Features

- **Training-Free & Zero Inference Artifacts**: Pure analytical optimization (`3×1D` monotone tone curves + linear-domain `3×3` CCM) baked into a `33³` 3D LUT—preserves 100% of physical telephoto sharpness without neural-network blur or hallucinations.
- **LOO Adaptive Gating**: Automatically prevents overfitting on low-texture or parallax-heavy scenes and safely falls back when alignment confidence is low.
- **Real-Time Phone Debugging**: Includes `watch_phone_and_align.py` for live `adb` capture pulling, 4-DOF similarity registration (`estimateAffinePartial2D`), and instant HTML visualization.

## Visual Results

### 1. Full-Resolution (`3072×4096`) PiP Overlay
The `3.5×` physical telephoto frame is color-aligned to the `1×` main camera and directly embedded back into the `1×` field of view:

![Full-Resolution Picture-in-Picture Alignment](assets/demo_fullres_pip.jpg)

### 2. Fixed 4500K WB: Original Camera vs. PA-DCR
Even when locking the stock camera white balance to `4500K`, the `1×` and `3.5×` sensors still exhibit `ΔE00 = 7.05 ~ 14.70` color mismatch. **PA-DCR** cuts median `ΔE00` by **75%–87%**:

| Scene (4500K Locked) | Stock Camera `ΔE00` (Mean / Med) | PA-DCR `ΔE00` (Mean / Med) | Comparison |
| :--- | :---: | :---: | :--- |
| **Stapler & Green Bag** | `7.05 / 6.14` | **`3.04 / 1.50`** | ![Stapler 4500K](assets/compare_stapler_4500k.jpg) |
| **Coffee Jar & Cup** | `13.10 / 11.32` | **`6.62 / 2.91`** | ![Coffee 4500K](assets/compare_coffee_4500k.jpg) |
| **Silver Keyboard** | `14.70 / 15.43` | **`3.14 / 2.01`** | ![Keyboard 4500K](assets/compare_keyboard_4500k.jpg) |

## Quantitative Results (`ΔE00`)

| Scene / Benchmark | Mean `ΔE00` | Median `ΔE00` | Notes |
| :--- | :---: | :---: | :--- |
| **Tissue Box & Plushies** | **1.10** | **0.94** | Below human perceptual threshold |
| **Noodle Cup & Wood Shelf** | **1.83** | **1.32** | Highlight + wood background unified |
| **Green Water Bottle** | **2.25** | **1.59** | Translucent & matte surfaces |
| **Coffee Jar & Wood Desk** | **3.83** | **3.25** | Close-range glass & warm wood |
| **LOO Benchmark (`tele_to_main`, 68 pairs)** | **4.34** | — | `133.0 ms` median fit time |

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run smoke test:
   ```bash
   python smoke_test.py
   ```
3. Live phone debugging via `adb` (auto-pulls new shots from phone and updates `live_debug/index.html`):
   ```bash
   python watch_phone_and_align.py
   ```

## Benchmark Comparison on Volga2K (N = 1,262)

We evaluate **PA-DCR** (training-free, online fitting) on the full **Volga2K** dataset (Huawei P40 Pro IMX700 RGGB vs. IMX608 RYYB, $N = 1,262$ pairs) against classic training-free baselines and **cmKAN (ICCV 2025)**:

| Method | Training-Free | Mean $\Delta E_{00}$ ↓ | Median $\Delta E_{00}$ ↓ | PSNR (dB) ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Unaligned (Baseline) | — | 7.53 | 6.63 | 21.64 |
| Histogram Matching | ✅ | 5.24 | 4.19 | 24.89 |
| Linear 3×3 CCM | ✅ | 5.20 | 4.11 | 24.11 |
| Reinhard (2001) | ✅ | 5.04 | 4.03 | 24.53 |
| **PA-DCR (Ours, `Src -> Ref`)** | ✅ | **4.66** | **3.59** | **25.09** |
| **PA-DCR (Ours, `Ref -> Src`)** | ✅ | **4.85** | **3.82** | **25.05** |

### Visual Comparison (Unaligned vs. cmKAN vs. PA-DCR Forward & Reverse)

![Volga2K 4-way PiP comparison](assets/compare_volga2k_4way_multi.jpg)
