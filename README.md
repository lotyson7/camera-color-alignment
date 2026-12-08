# Camera Color Alignment

Match the color of two photographs of the same scene on a CPU. The reference can come from another camera, or from a phone’s main lens when correcting its telephoto lens. The program estimates the mapping from corresponding patches and applies it to the full source photo.

## Run

Use Python 3.10+ and install the dependencies. The smoke test generates its own inputs.

```sh
python -m pip install -r requirements.txt
python smoke_test.py
python camera_color.py pair tele.jpg main.jpg corrected.jpg --report audit.json --cube match.cube
```

The pair command expects overlapping viewpoints of a static scene. It honors EXIF orientation and converts embedded ICC profiles to sRGB before processing. The corrected image keeps the source view and pixel dimensions after orientation. If there is insufficient reliable correspondence, it saves the source appearance and reports the fallback. The optional 3D LUT operates on sRGB values.

The JSON report records patch counts and held-out CIEDE2000 (ΔE00) scores. For each pair, spatial blocks 0–2 fit the mappings, block 3 selects the mapping and strength, and block 4 measures the result. Correspondence is estimated over the scene before this split. The report describes color error on reliable corresponding patches within the same pair.

Use `--lut-size 17`, `33`, or `65` to change the grid. Use `--lut-size 0` to evaluate the mapping directly per pixel. The default is 33.

## Extended experiments

```sh
python benchmark_belfast.py path/to/belfast/original belfast_report.json
```

Download the dataset from [Queen’s University Belfast](https://doi.org/10.17034/d6e61e57-ccd0-4ab6-bc5e-ff3b81294e45). Give the benchmark the folder containing `60D`, `Hisense`, `iPad`, `iPhone6P`, `Olympus`, and `Samsung`. See [BENCHMARKS.md](BENCHMARKS.md) for the pairing protocol, coverage and measured results.

The experimental single-photo mode uses a fitted model for the source device and lens:

```sh
python camera_color.py scene photo.jpg corrected.jpg --model scene_model.json --report audit.json
python -m pip install psutil
python benchmark_lut.py photo.jpg scene_model.json lut_runtime.json
```

The single-photo experiment used a private dataset. Its trained model and photographs are excluded from this source bundle. Colored lighting, parallax, movement, uneven local processing and clipped highlights can limit the quality of a global mapping.
