"""Compare direct inference with compiled CPU LUTs on the same image and mapping."""
import argparse
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
from threading import Event, Thread

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

from camera_color import apply_scene, bake_lut, read_srgb, render


def timed(call, repeats):
    samples=[]
    for _ in range(repeats):
        start=perf_counter()
        result=call()
        samples.append(perf_counter()-start)
    return result, samples


def memory(call):
    import psutil
    process=psutil.Process()
    start=process.memory_info().rss
    observations=[start]
    done=Event()
    def sample():
        while not done.wait(.002):
            observations.append(process.memory_info().rss)
    thread=Thread(target=sample)
    thread.start()
    try:
        value=call()
        observations.append(process.memory_info().rss)
    finally:
        done.set()
        thread.join()
    return value,(max(observations)-start)/2**20


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--repeats",type=int,default=3)
    args=p.parse_args()
    if args.repeats < 1:
        p.error("--repeats must be at least one")
    image,exif=read_srgb(args.image)
    bundle,audit=apply_scene(argparse.Namespace(lens=None,model=args.model),image,exif)
    if not np.any(bundle["strength"]):
        raise ValueError("Benchmark needs a sample with a nonzero learned correction.")
    data=dict(
        platform=platform.platform(),processor=platform.processor(),size=image.size,
        **audit,repeats=args.repeats,methods={},
        timing_scope="In-memory render only. JPEG decode, alignment, training and disk I/O excluded.",
        memory_scope="Additional sampled peak process RSS above each method's starting point. Not whole-process memory and dependent on allocator reuse.",
    )
    small=image.copy()
    small.thumbnail((256,256))
    render(small,bundle,lut_size=0)
    _, direct_times=timed(lambda:render(image,bundle,lut_size=0),args.repeats)
    direct,direct_rss=memory(lambda:render(image,bundle,lut_size=0))
    data["methods"]["direct"]={"median_s":median(direct_times),"times_s":direct_times,
                                "extra_peak_rss_mb":direct_rss}
    pixels=image.width*image.height
    sample=np.random.default_rng(294).choice(pixels,min(pixels,25000),replace=False)
    ideal=rgb2lab(np.asarray(direct).reshape(-1,3)[sample]/255.)
    del direct
    for size in (17,33,65):
        lut,bake=timed(lambda:bake_lut(bundle,size),args.repeats)
        _, warm=timed(lambda:image.filter(lut),args.repeats)
        _,cold=timed(lambda:render(image,bundle,lut_size=size),args.repeats)
        approx,rss=memory(lambda:render(image,bundle,lut_size=size))
        diff=deltaE_ciede2000(rgb2lab(np.asarray(approx).reshape(-1,3)[sample]/255.),ideal)
        data["methods"][str(size)]=dict(
            bake_s=median(bake),warm_s=median(warm),cold_s=median(cold),
            cold_speedup=median(direct_times)/median(cold),
            delta_e_mean=float(diff.mean()),delta_e_p95=float(np.quantile(diff,.95)),
            delta_e_max=float(diff.max()),extra_peak_rss_mb=rss,
            table_bytes_float32=size**3*3*4,
        )
        print(f"Finished {size} x {size} x {size} LUT grid",flush=True)
    args.output.write_text(json.dumps(data,indent=2),encoding="utf-8")
    print(json.dumps(data,indent=2))


if __name__=="__main__":
    main()
