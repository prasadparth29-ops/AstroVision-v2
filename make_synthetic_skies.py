import csv
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

N = 60
SEED = 0
OUT_FOLDER = "synthetic_images"
CATALOG_FILE = "hygdata_v41.csv"
W, H = 1440, 1920
FOV_RANGE = (25.0, 70.0)
DEC_RANGE = (-30.0, 60.0)
MAG_LIMIT = 6.2
MIN_BRIGHT_STARS = 8
HORIZON_FRAC = 0.85
JPEG_QUALITY = 92

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()


def project(ra_d, dec_d, ra0, dec0, roll_deg, fov_long):
    f = (max(W, H) / 2) / np.tan(np.radians(fov_long) / 2)
    ra, dec = np.radians(ra_d), np.radians(dec_d)
    a0, d0 = np.radians(ra0), np.radians(dec0)
    cosc = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(ra - a0)
    xt = np.cos(dec) * np.sin(ra - a0) / cosc
    yt = (np.cos(d0) * np.sin(dec) - np.sin(d0) * np.cos(dec) * np.cos(ra - a0)) / cosc
    roll = np.radians(roll_deg)
    xr = xt * np.cos(roll) - yt * np.sin(roll)
    yr = xt * np.sin(roll) + yt * np.cos(roll)
    return np.column_stack((W / 2 - f * xr, H / 2 - f * yr)), cosc


def star_tint(ci):
    ci = np.where(np.isfinite(ci), ci, 0.6)
    t = np.clip((ci + 0.2) / 1.8, 0, 1)
    r = 0.78 + 0.22 * t
    g = 0.86 + 0.09 * (1 - abs(2 * t - 1)) - 0.16 * t
    b = 1.0 - 0.55 * t
    return np.stack([r, g, b], axis=1)


def count_bright(bright, ra0, dec0, roll, fov):
    xy, cosc = project(bright["ra"].values * 15.0, bright["dec"].values, ra0, dec0, roll, fov)
    inside = (cosc > 0.05) & (xy[:, 0] > 0) & (xy[:, 0] < W) & (xy[:, 1] > 0) & (xy[:, 1] < H * HORIZON_FRAC)
    return int(inside.sum())


def render(cat, ra0, dec0, roll_deg, fov_long, rng):
    px_py, cosc = project(cat["ra"].values * 15.0, cat["dec"].values, ra0, dec0, roll_deg, fov_long)
    px, py = px_py[:, 0], px_py[:, 1]
    keep = (cosc > 0.05) & (px > -10) & (px < W + 10) & (py > -10) & (py < H + 10)

    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    sky = np.array([7, 9, 15], np.float32) + yy ** 2 * np.array([14, 12, 9], np.float32)
    img = np.repeat(sky, W, axis=1).copy()

    base = int(H * rng.uniform(0.86, 0.93))
    prof = cv2.GaussianBlur(rng.normal(0, 1, (1, W)).astype(np.float32), (0, 0), sigmaX=25)[0]
    prof = base + prof / (np.abs(prof).max() + 1e-6) * H * 0.04
    ground = np.arange(H)[:, None] > prof[None, :]

    tint = star_tint(cat["ci"].values.astype(float))
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    mags = cat["mag"].values
    for i in np.where(keep)[0]:
        amp = 255.0 * 10 ** (-0.4 * (mags[i] - 1.5))
        if amp < 3:
            continue
        sig = 1.4 + 0.45 * max(0.0, 4.0 - mags[i])
        r = int(4 * sig) + 1
        x0, x1 = max(int(px[i]) - r, 0), min(int(px[i]) + r + 1, W)
        y0, y1 = max(int(py[i]) - r, 0), min(int(py[i]) + r + 1, H)
        if x0 >= x1 or y0 >= y1:
            continue
        g = np.exp(-((gx[y0:y1, x0:x1] - px[i]) ** 2 + (gy[y0:y1, x0:x1] - py[i]) ** 2) / (2 * sig ** 2))
        img[y0:y1, x0:x1] += (amp * g)[..., None] * tint[i][None, None, :]

    img[ground] = np.array([3, 3, 4], np.float32)
    img += rng.normal(0, 1.0, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    cat = pd.read_csv(HERE / CATALOG_FILE, low_memory=False)
    cat = cat[(cat["id"] != 0) & (cat["mag"] < MAG_LIMIT)].reset_index(drop=True)   # id 0 == Sun
    bright = cat[cat["mag"] < 3.5]
    rng = np.random.RandomState(SEED)
    out = HERE / OUT_FOLDER
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"'{OUT_FOLDER}' already has files in it. Empty or rename it first.")
    out.mkdir(exist_ok=True)

    rows, tried = [], 0
    while len(rows) < N:
        tried += 1
        ra0 = rng.uniform(0, 360)
        dec0 = np.degrees(np.arcsin(rng.uniform(np.sin(np.radians(DEC_RANGE[0])), np.sin(np.radians(DEC_RANGE[1])))))
        roll, fov = rng.uniform(-30, 30), rng.uniform(*FOV_RANGE)
        if count_bright(bright, ra0, dec0, roll, fov) < MIN_BRIGHT_STARS:
            continue
        rgb = render(cat, ra0, dec0, roll, fov, rng)
        name = f"sky_{len(rows):03d}_ra{ra0 / 15:04.1f}h_dec{dec0:+03.0f}_fov{fov:02.0f}.jpg"
        cv2.imwrite(str(out / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        rows.append((name, ra0, dec0, roll, fov, W, H))
        print(f"[{len(rows)}/{N}] {name}")

    with open(out / "truth.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "ra0_deg", "dec0_deg", "roll_deg", "fov_long_deg", "width", "height"])
        w.writerows(rows)
    print(f"saved {N} photos and truth.csv in {out}  ({tried} candidate skies tried)")


if __name__ == "__main__":
    main()