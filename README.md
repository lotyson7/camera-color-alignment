# Camera Color Alignment (PA-DCR)

Training-free, zero-artifact cross-camera & multi-focal color alignment (`1× Main ↔ 3.5× Telephoto` and `Sony A6400`), featuring **Photometric-Affine Decoupled Color Alignment (PA-DCR)** with **Leave-One-Out (LOO) Adaptive Gating**.

## Key Features

- **Training-Free & Zero Inference Artifacts**: Pure analytical optimization (`3×1D` monotone tone curves + linear-domain `3×3` CCM) baked into a `33³` 3D LUT—preserves 100% of physical telephoto sharpness without neural-network blur or hallucinations.
- **LOO Adaptive Gating**: Automatically prevents overfitting on low-texture or parallax-heavy scenes and safely falls back when alignment confidence is low.
- **Real-Time Phone Debugging**: Includes `watch_phone_and_align.py` for live `adb` capture pulling, 4-DOF similarity registration (`estimateAffinePartial2D`), and instant HTML visualization.

## Visual Result (Full-Resolution `3072×4096` PiP Overlay)

The `3.5×` physical telephoto frame is color-aligned to the `1×` main camera and directly embedded back into the `1×` field of view:

![Full-Resolution Picture-in-Picture Alignment](assets/demo_fullres_pip.jpg)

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
