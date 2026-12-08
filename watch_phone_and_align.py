import os
import subprocess
import time
from pathlib import Path
import cv2
import numpy as np
from skimage.color import rgb2lab, deltaE_ciede2000

from pair_model import apply_pa_dcr_family, fit_pa_dcr_with_loo

ADB = os.path.expandvars(r"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe")
DEVICE = "10AFAT0UGP002UM"
PHONE_DIRS = ["/sdcard/Pictures/ColorAlign", "/sdcard/DCIM/Camera"]
OUT_DIR = Path(__file__).parent / "live_debug"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def list_phone_jpgs():
    files = []
    for d in PHONE_DIRS:
        res = subprocess.run(
            [ADB, "-s", DEVICE, "shell", f"ls -1t {d}/*.jpg 2>/dev/null | head -n 6"],
            capture_output=True, text=True
        )
        for line in res.stdout.splitlines():
            p = line.strip()
            if p.endswith(".jpg"):
                files.append(p)
    return files


def pull_file(remote_path: str) -> Path:
    local_path = OUT_DIR / Path(remote_path).name
    subprocess.run([ADB, "-s", DEVICE, "pull", remote_path, str(local_path)], check=True, stdout=subprocess.DEVNULL)
    return local_path


def process_pair(p_main: Path, p_tele: Path, idx: int):
    im1 = cv2.resize(cv2.imread(str(p_main)), (600, 800))
    im2 = cv2.resize(cv2.imread(str(p_tele)), (600, 800))
    orb = cv2.ORB_create(3000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    kp1, des1 = orb.detectAndCompute(cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY), None)
    kp2, des2 = orb.detectAndCompute(cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY), None)
    if des1 is None or des2 is None:
        return None
    matches = sorted(bf.match(des2, des1), key=lambda x: x.distance)[:300]
    pts2 = np.float32([kp2[m.queryIdx].pt for m in matches])
    pts1 = np.float32([kp1[m.trainIdx].pt for m in matches])
    M, mask = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if M is None or mask.sum() < 12:
        return None
    if np.hypot(M[0, 0], M[0, 1]) < 1.0:
        im1, im2 = im2, im1
        kp1, des1, kp2, des2 = kp2, des2, kp1, des1
        matches = sorted(bf.match(des2, des1), key=lambda x: x.distance)[:300]
        pts2 = np.float32([kp2[m.queryIdx].pt for m in matches])
        pts1 = np.float32([kp1[m.trainIdx].pt for m in matches])
        M, mask = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        if M is None or mask.sum() < 12:
            return None

    warped1 = cv2.warpAffine(im1, M, (600, 800))
    valid = warped1.sum(axis=2) > 0
    src_s, dst_s, bids = [], [], []
    for y in range(40, 760, 32):
        for x in range(40, 560, 32):
            if valid[y:y + 16, x:x + 16].all():
                c1 = warped1[y:y + 16, x:x + 16].mean(axis=(0, 1))[::-1] / 255.0
                c2 = im2[y:y + 16, x:x + 16].mean(axis=(0, 1))[::-1] / 255.0
                src_s.append(c2)
                dst_s.append(c1)
                bids.append((y // 250) * 3 + (x // 200))
    res = fit_pa_dcr_with_loo(np.array(src_s, np.float32), np.array(dst_s, np.float32), np.array(bids))
    model = res[0] if isinstance(res, tuple) else res
    im2_rgb = im2[:, :, ::-1].astype(np.float32) / 255.0
    aligned_rgb = apply_pa_dcr_family(im2_rgb.reshape(-1, 3), model).reshape(im2_rgb.shape)
    aligned_bgr = (np.clip(aligned_rgb[:, :, ::-1], 0, 1) * 255).astype(np.uint8)

    des_list = []
    for y in range(40, 760, 32):
        for x in range(40, 560, 32):
            if valid[y:y + 16, x:x + 16].all():
                c1 = warped1[y:y + 16, x:x + 16].mean(axis=(0, 1))[::-1] / 255.0
                c2 = aligned_rgb[y:y + 16, x:x + 16].mean(axis=(0, 1))
                des_list.append(float(deltaE_ciede2000(rgb2lab(c1.reshape(1, 1, 3)), rgb2lab(c2.reshape(1, 1, 3)))[0, 0]))
    arr = np.array(des_list)
    M_inv, _ = cv2.estimateAffinePartial2D(pts2, pts1, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if M_inv is None:
        return None
    wt = cv2.warpAffine(aligned_bgr, M_inv, (600, 800))
    m_pip = wt.sum(axis=2) > 0
    pip = im1.copy()
    pip[m_pip] = wt[m_pip]
    pip_name = f"pip_{idx}.jpg"
    cv2.imwrite(str(OUT_DIR / pip_name), pip)
    return arr.mean(), np.median(arr), pip_name


def write_html(records):
    rows = "\n".join(
        f"<div style='margin:16px 0'><h3>#{i} | mean ΔE00={m:.2f}, median={med:.2f}</h3>"
        f"<img src='{img}' style='max-width:480px;border:1px solid #ccc'/></div>"
        for i, m, med, img in reversed(records)
    )
    html = f"<html><head><meta charset='utf-8'><meta http-equiv='refresh' content='3'></head><body><h2>ColorAlign 实时调试</h2>{rows}</body></html>"
    (OUT_DIR / "index.html").write_text(html, encoding="utf-8")


def main():
    seen = set(list_phone_jpgs())
    pending = []
    records = []
    write_html(records)
    print(f"正在监听手机拍照... 浏览器打开: {(OUT_DIR / 'index.html').as_uri()}")
    while True:
        time.sleep(1.5)
        for p in list_phone_jpgs():
            if p not in seen:
                seen.add(p)
                local_p = pull_file(p)
                print(f"拉取新图: {local_p.name}")
                pending.append(local_p)
                if len(pending) >= 2:
                    p1, p2 = pending[-2], pending[-1]
                    pending.clear()
                    res = process_pair(p1, p2, len(records) + 1)
                    if res:
                        m, med, img = res
                        records.append((len(records) + 1, m, med, img))
                        write_html(records)
                        print(f"完成 #{len(records)}: mean ΔE00={m:.2f}, median={med:.2f}")


if __name__ == "__main__":
    main()
