"""Check the CPU CLI using generated images and verify test-block isolation."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from pair_model import compare


def test_holdout_isolation():
    rng = np.random.default_rng(13)
    source = rng.uniform(.06, .72, (300, 3))
    reference = np.clip(source ** .73 * [1, .96, 1.04], 0, 1)
    blocks = np.arange(len(source)) % 5
    first = compare(source, reference, blocks)
    reference[blocks == 4] = 1 - reference[blocks == 4]
    second = compare(source, reference, blocks)
    assert first["model"] == second["model"]
    assert first["strength"] == second["strength"]
    assert first["metrics"]["selected"]["mean"] != second["metrics"]["selected"]["mean"]


def test_cli():
    rng = np.random.default_rng(11)
    coarse = Image.fromarray(rng.integers(25, 200, (92, 92, 3), dtype=np.uint8))
    source = coarse.resize((640, 640), Image.Resampling.BICUBIC)
    color = (np.asarray(source) / 255) ** .73 * [1, .96, 1.04]
    reference = Image.fromarray(np.rint(np.clip(color, 0, 1) * 255).astype(np.uint8))
    blank = Image.new("RGB", source.size, (90, 110, 140))

    with TemporaryDirectory() as directory:
        root = Path(directory)
        source.save(root / "source.png")
        reference.save(root / "reference.png")
        blank.save(root / "blank.png")
        cli = Path(__file__).with_name("camera_color.py")
        command = [sys.executable, str(cli), "pair", "source.png", "reference.png",
                   "out.png", "--cube", "map.cube", "--report", "audit.json", "--lut-size", "17"]
        subprocess.run(command, cwd=root, check=True, capture_output=True, text=True)
        report = json.loads((root / "audit.json").read_text(encoding="utf-8"))
        assert report["applied_strength"] > 0
        scores = report["audit"]["metrics"]
        assert scores["selected"]["mean"] < scores["identity"]["mean"]
        assert len((root / "map.cube").read_text().splitlines()) == 2 + 17**3
        with Image.open(root / "out.png") as output:
            assert output.size == source.size
            assert not np.array_equal(source, output)

        command[4] = "blank.png"
        subprocess.run(command, cwd=root, check=True, capture_output=True, text=True)
        report = json.loads((root / "audit.json").read_text(encoding="utf-8"))
        assert report["applied_strength"] == 0
        with Image.open(root / "out.png") as output:
            assert np.array_equal(source, output)


if __name__ == "__main__":
    test_holdout_isolation()
    test_cli()
    print("Passed: paired CLI, LUT export, fallback, and holdout isolation")
