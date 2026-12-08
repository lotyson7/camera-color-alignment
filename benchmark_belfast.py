"""Reference-assisted validation on Queen's University Belfast's Color Alignment data."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from camera_color import align_samples, read_srgb
from pair_model import compare

CAMERAS = ("Hisense", "iPad", "iPhone6P", "Olympus", "Samsung")
DATASET = "https://doi.org/10.17034/d6e61e57-ccd0-4ab6-bc5e-ff3b81294e45"


def evaluate(job):
    root, camera, scene = job
    source = root / camera / f'{scene}{"" if camera == "Olympus" else "A"}.jpg'
    target = root / "60D" / f"{scene}A.jpg"
    row = dict(scene=scene, source_camera=camera, target_camera="60D")
    try:
        src,_ = read_srgb(source)
        ref,_ = read_srgb(target)
        colors, targets, blocks = align_samples(src,ref)
        result = compare(colors, targets, blocks)
    except (ValueError, OSError) as exc:
        return dict(row, status="not_aligned", reason=str(exc))
    result.pop("model", None)
    return dict(row, **result)


def summary(rows):
    groups={}
    for camera in ("all",*CAMERAS):
        chosen = [r for r in rows if camera == "all" or r["source_camera"] == camera]
        scored = [r for r in chosen if r["status"] == "scored"]
        groups[camera] = dict(attempted=len(chosen), scored=len(scored),
                              status=dict(Counter(r["status"] for r in chosen)))
        if not scored:
            continue
        groups[camera]["metrics"]={
            method:{metric:float(np.mean([r["metrics"][method][metric] for r in scored]))
                    for metric in ("mean","p90")}
            for method in ("identity","classic","anchored","selected")
        }
        groups[camera]["scenes_improving_over_classic"] = sum(
            r["metrics"]["selected"]["mean"] < r["metrics"]["classic"]["mean"]-.001 for r in scored
        )
        groups[camera]["scenes_regressing_over_classic"] = sum(
            r["metrics"]["selected"]["mean"] > r["metrics"]["classic"]["mean"]+.001 for r in scored
        )
    return groups


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path,help="Directory containing 60D, Hisense, iPad, iPhone6P, Olympus, Samsung")
    parser.add_argument("report",type=Path)
    args=parser.parse_args()
    cv.setNumThreads(1)
    jobs=[(args.dataset, camera, scene) for camera in CAMERAS for scene in range(1,21)]
    with ThreadPoolExecutor(5) as pool:
        results=[]
        for index,row in enumerate(pool.map(evaluate,jobs),1):
            results.append(row)
            if index%20==0:
                print(f"Processed {index}/{len(jobs)} pairs",flush=True)
    report=dict(dataset=DATASET,protocol="Same scenery IDs, A captures (Olympus unsuffixed). Spatial-block split per scene pair.",
                summary=summary(results),per_pair=results)
    args.report.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report["summary"],indent=2))
