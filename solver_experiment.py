
import csv
import math
import os
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

SETS = {"real": "real_images", "synthetic": "synthetic_images"}
WEIGHTS_NAME = "epoch_best_loss313.pth"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

LEVELS = {"light": (120.0, 0.005), "medium": (60.0, 0.015), "heavy": (30.0, 0.03)}
SEED = 0

MAX_SIDE = 2000
AGREE_FRAC = 0.01

TILE = 512
MARGIN = 64

CHECK_ONLY = False
PLOT_ONLY = False
EXAMPLE_COUNT = 5
EXAMPLE_LEVEL = "heavy"
try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
os.chdir(HERE)
import plate_solver as ps

def double_conv(input_channels, output_channels):
    convolutions = nn.Sequential(
        nn.Conv2d(in_channels=input_channels, out_channels=output_channels, kernel_size=3, stride=1, padding=1),
        nn.LeakyReLU(inplace=True),
        nn.Conv2d(in_channels=output_channels, out_channels=output_channels, kernel_size=3, stride=1, padding=1),
        nn.LeakyReLU(inplace=True)
    )
    return convolutions


class Unet(nn.Module):
    def __init__(self):
        super(Unet, self).__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dconv_1 = double_conv(3, 32)
        self.dconv_2 = double_conv(32, 64)
        self.dconv_3 = double_conv(64, 128)
        self.dconv_4 = double_conv(128, 256)
        self.dconv_5 = double_conv(256, 512)

        self.tconv_1 = nn.ConvTranspose2d(in_channels=512, out_channels=256, kernel_size=2, stride=2)
        self.uconv_1 = double_conv(512, 256)
        self.tconv_2 = nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=2, stride=2)
        self.uconv_2 = double_conv(256, 128)
        self.tconv_3 = nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=2, stride=2)
        self.uconv_3 = double_conv(128, 64)
        self.tconv_4 = nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=2, stride=2)
        self.uconv_4 = double_conv(64, 32)
        self.uconv_5 = nn.Conv2d(in_channels=32, out_channels=3, kernel_size=1, stride=1)

    def forward(self, image):
        # encoder
        x1 = self.dconv_1(image)
        x2 = self.maxpool(x1)
        x3 = self.dconv_2(x2)
        x4 = self.maxpool(x3)
        x5 = self.dconv_3(x4)
        x6 = self.maxpool(x5)
        x7 = self.dconv_4(x6)
        x8 = self.maxpool(x7)
        x9 = self.dconv_5(x8)
        # bottleneck
        x10 = x9
        # decoder
        x11 = self.tconv_1(x10)
        x12 = torch.cat([x11, x7], dim=1)
        x13 = self.uconv_1(x12)
        x14 = self.tconv_2(x13)
        x15 = torch.cat([x14, x5], dim=1)
        x16 = self.uconv_2(x15)
        x17 = self.tconv_3(x16)
        x18 = torch.cat([x17, x3], dim=1)
        x19 = self.uconv_3(x18)
        x20 = self.tconv_4(x19)
        x21 = torch.cat([x20, x1], dim=1)
        x22 = self.uconv_4(x21)
        x23 = self.uconv_5(x22)
        return x23


def denoise_float(model, rgb, device):
    img = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
    _, H, W = img.shape
    out = torch.zeros_like(img)
    for y0 in range(0, H, TILE):
        for x0 in range(0, W, TILE):
            y1, x1 = min(y0 + TILE, H), min(x0 + TILE, W)
            ya, xa = max(y0 - MARGIN, 0), max(x0 - MARGIN, 0)
            yb, xb = min(y1 + MARGIN, H), min(x1 + MARGIN, W)
            win = img[:, ya:yb, xa:xb].unsqueeze(0).to(device)
            h, w = win.shape[-2:]
            win = F.pad(win, (0, (-w) % 16, 0, (-h) % 16), mode="replicate")
            with torch.no_grad():
                res = model(win)[:, :, :h, :w].clamp(0, 1)[0].cpu()
            out[:, y0:y1, x0:x1] = res[:, y0 - ya:y1 - ya, x0 - xa:x1 - xa]
    return out.permute(1, 2, 0).numpy()

def load_image(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = img.size
    if MAX_SIDE and max(w, h) > MAX_SIDE:
        s = MAX_SIDE / max(w, h)
        img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255


def add_noise(rgb, scale, sigma, seed):
    rng = np.random.default_rng(seed)
    shot = rng.poisson(np.clip(rgb, 0, 1) * scale) / scale
    return np.clip(shot + rng.normal(0.0, sigma, rgb.shape), 0, 1).astype(np.float32)


def to_bgr_u8(rgb):
    return cv2.cvtColor((np.clip(rgb, 0, 1) * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)

def solve_one(rgb, index):
    cv2.setRNGSeed(SEED)
    return ps.solve(to_bgr_u8(rgb), index)


def project_index(found, index):
    _, Hm, ra0, dec0 = found
    plane = ps.sky_to_plane(index["ra_d"], index["dec"], ra0, dec0)
    ok = ~np.isnan(plane[:, 0])
    out = np.full((len(plane), 2), np.nan)
    if ok.any():
        out[ok] = cv2.perspectiveTransform(plane[ok].astype(np.float64).reshape(-1, 1, 2), Hm).reshape(-1, 2)
    return out


def fit_error(found_ref, found, index, w, h):
    a, b = project_index(found_ref, index), project_index(found, index)
    inside = (a[:, 0] > 0) & (a[:, 0] < w) & (a[:, 1] > 0) & (a[:, 1] < h)
    d = np.linalg.norm(a[inside] - b[inside], axis=1)
    d = d[np.isfinite(d)]
    return float(np.median(d)) if len(d) >= 3 else float("inf")


def truth_error(found, index, truth, w, h):
    import make_synthetic_skies as gen
    t_xy, cosc = gen.project(index["ra_d"], index["dec"], truth["ra0_deg"], truth["dec0_deg"],
                             truth["roll_deg"], truth["fov_long_deg"])
    inside = (cosc > 0.05) & (t_xy[:, 0] > 0) & (t_xy[:, 0] < w) & (t_xy[:, 1] > 0) & (t_xy[:, 1] < h * gen.HORIZON_FRAC)
    f_xy = project_index(found, index)
    d = np.linalg.norm(f_xy[inside] - t_xy[inside], axis=1)
    d = d[np.isfinite(d)]
    return float(np.median(d)) if len(d) >= 3 else float("nan")


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - m), min(1.0, c + m)


def evaluate_image(rgb, k, index, denoise_fn, fits, truth):
    h, w = rgb.shape[:2]
    found0 = solve_one(rgb, index)
    rec = {"orig_solved": found0 is not None, "orig_stars": 0 if found0 is None else len(found0[0])}
    if truth is not None:
        rec["orig_truth_err_px"] = truth_error(found0, index, truth, w, h) if found0 else float("nan")
    fits["orig"] = found0
    if found0 is None or CHECK_ONLY:
        return rec
    tol = AGREE_FRAC * math.hypot(w, h)
    for level, (scale, sigma) in LEVELS.items():
        noisy = add_noise(rgb, scale, sigma, SEED * 100003 + k)
        for cond, img in (("noisy", noisy), ("den", denoise_fn(noisy))):
            f = solve_one(img, index)
            err = fit_error(found0, f, index, w, h) if f is not None else float("nan")
            rec[f"{level}_{cond}_solved"] = f is not None
            rec[f"{level}_{cond}_stars"] = 0 if f is None else len(f[0])
            rec[f"{level}_{cond}_err_px"] = err
            rec[f"{level}_{cond}_agree"] = bool(f is not None and err < tol)
            if truth is not None:
                rec[f"{level}_{cond}_truth_err_px"] = truth_error(f, index, truth, w, h) if f is not None else float("nan")
            fits[(level, cond)] = (f, err, tol)
    return rec


def csv_columns(has_truth):
    cols = ["image", "orig_solved", "orig_stars"] + (["orig_truth_err_px"] if has_truth else [])
    for lv in LEVELS:
        for c in ("noisy", "den"):
            cols += [f"{lv}_{c}_{m}" for m in ("solved", "stars", "err_px", "agree")]
            if has_truth:
                cols.append(f"{lv}_{c}_truth_err_px")
    return cols


def read_results(csv_path):
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for key, v in r.items():
            if key.endswith(("solved", "agree")):
                r[key] = v == "True"
    return rows


def counts(rows):
    ok = [r for r in rows if r["orig_solved"]]
    out = {}
    for lv in LEVELS:
        kn = sum(r[f"{lv}_noisy_agree"] for r in ok)
        kd = sum(r[f"{lv}_den_agree"] for r in ok)
        rescued = sum((not r[f"{lv}_noisy_agree"]) and r[f"{lv}_den_agree"] for r in ok)
        lost = sum(r[f"{lv}_noisy_agree"] and (not r[f"{lv}_den_agree"]) for r in ok)
        out[lv] = (len(ok), kn, kd, rescued, lost)
    return out


def summary_text(name, rows):
    n_all = len(rows)
    n0 = sum(r["orig_solved"] for r in rows)
    lines = [f"**{name} photos**: the solver found a fit on {n0} of {n_all} original photos; "
             f"the table covers those {n0}. A noisy or denoised run counts as a success when its fit "
             f"agrees with the fit on the original photo.", ""]
    if "orig_truth_err_px" in rows[0]:
        errs = [float(r["orig_truth_err_px"]) for r in rows if r["orig_solved"] and r["orig_truth_err_px"] not in ("nan", "")]
        good = sum(e < 5 for e in errs)
        lines += [f"Against the true sky: {good} of {n0} fits on the original synthetic photos are within 5 px of the truth.", ""]
    if n0 == 0:
        return "\n".join(lines) + "\nNothing to compare.\n"
    lines += ["| Noise level | Noisy photo: success | Denoised photo: success | Rescued by denoising | Lost by denoising |",
              "|---|---|---|---|---|"]
    for lv, (n, kn, kd, rescued, lost) in counts(rows).items():
        sc, sg = LEVELS[lv]
        cell = lambda k: f"{k}/{n} ({100 * k / n:.0f}%, 95% CI {100 * wilson(k, n)[0]:.0f}-{100 * wilson(k, n)[1]:.0f}%)"
        lines.append(f"| {lv} (scale {sc:g}, sigma {sg:g}) | {cell(kn)} | {cell(kd)} | {rescued} | {lost} |")
    return "\n".join(lines) + "\n"


def plot_comparison(results):
    names = [n for n in SETS if n in results and len(results[n])]
    if not names:
        return
    fig, axes = plt.subplots(1, len(names), figsize=(6.2 * len(names), 5.2), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], names):
        rows = results[name]
        c = counts(rows)
        n0 = c[next(iter(LEVELS))][0]
        x = np.arange(len(LEVELS))
        for off, (label, idx, color) in zip((-0.19, 0.19), (("noisy photo", 1, "#d95f02"), ("denoised photo", 2, "#1b9e77"))):
            vals = np.array([100 * c[lv][idx] / n0 if n0 else 0 for lv in LEVELS])
            ci = np.array([wilson(c[lv][idx], n0) for lv in LEVELS]) * 100
            ax.bar(x + off, vals, 0.36, label=label, color=color,
                   yerr=[vals - ci[:, 0], ci[:, 1] - vals], capsize=4, error_kw={"lw": 1})
            for xi, lv, hi in zip(x + off, LEVELS, ci[:, 1]):
                ax.text(xi, min(hi + 2, 106), f"{c[lv][idx]}/{n0}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([lv for lv in LEVELS])
        ax.set_ylim(0, 115)
        ax.set_xlabel("noise level")
        ax.set_title(f"{name} photos\n{n0} of {len(rows)} solved on the original", fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("solver success (%)")
    axes[0][-1].legend(loc="upper right")
    fig.suptitle("Constellation solver: does denoising help?", fontsize=13)
    fig.text(0.5, -0.02, "success = the solver finds a fit that agrees with the fit it found on the original (noise-free) photo. "
             "Only photos solved on the original are counted. Error bars: 95% confidence interval.",
             ha="center", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(HERE / "solver_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved solver_comparison.png")


def pick_examples(rows):
    solved = [r["image"] for r in rows if r["orig_solved"]]
    if not solved:
        return []
    pick = np.random.RandomState(SEED).choice(len(solved), min(EXAMPLE_COUNT, len(solved)), replace=False)
    return [solved[i] for i in sorted(pick)]


def save_examples(chosen, index, denoise_fn, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    scale, sigma = LEVELS[EXAMPLE_LEVEL]
    for n, (path, k, fits) in enumerate(chosen, 1):
        rgb = load_image(path)
        h, w = rgb.shape[:2]
        noisy = add_noise(rgb, scale, sigma, SEED * 100003 + k)
        panels = [("original photo", rgb, fits["orig"], None),
                  (f"noisy ({EXAMPLE_LEVEL})", noisy, *fits[(EXAMPLE_LEVEL, "noisy")][:1], fits[(EXAMPLE_LEVEL, "noisy")][1:]),
                  ("denoised", denoise_fn(noisy), *fits[(EXAMPLE_LEVEL, "den")][:1], fits[(EXAMPLE_LEVEL, "den")][1:])]
        fig, axes = plt.subplots(1, 3, figsize=(21, 7 * h / w + 1.2))
        for ax, (title, img, found, extra) in zip(axes, panels):
            bgr = to_bgr_u8(img)
            if found is not None:
                bgr = ps.draw_lines(bgr, found[1], found[2], found[3], index)
            ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if found is None:
                status = "no fit found"
            else:
                ax.scatter(found[0][:, 0], found[0][:, 1], s=80, edgecolors='lime', facecolors='none', linewidth=1.5)
                if extra is None:
                    status = f"fit found ({len(found[0])} stars)"
                else:
                    err, tol = extra
                    status = (f"fit agrees with the original (error {err:.1f} px)" if err < tol
                              else f"fit DIFFERS from the original (error {err:.0f} px)")
            ax.set_title(f"{title}\n{status}", fontsize=12)
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / f"example_{n}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"  example_{n}.png  <-  {path.name}")

def run_set(name, folder, index, denoise_fn):
    img_dir = HERE / folder
    paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS) if img_dir.is_dir() else []
    if not paths:
        print(f"\n[{name}] no photos in {folder}/, skipped")
        return None
    truth = {}
    if (img_dir / "truth.csv").exists():
        with open(img_dir / "truth.csv", newline="") as f:
            truth = {r["image"]: {k: float(v) for k, v in r.items() if k != "image"} for r in csv.DictReader(f)}
    print(f"\n[{name}] {len(paths)} photos{' (true pointing known)' if truth else ''}")
    out_dir = HERE / f"solver_results_{name}"
    out_dir.mkdir(exist_ok=True)
    rows, all_fits = [], {}
    for k, p in enumerate(paths):
        t = time.time()
        fits = {}
        try:
            rec = evaluate_image(load_image(p), k, index, denoise_fn, fits, truth.get(p.name))
        except Exception as e:
            print(f"  [{k + 1}/{len(paths)}] {p.name}: skipped ({e})")
            continue
        rec["image"] = p.name
        rows.append(rec)
        all_fits[p.name] = (p, k, fits)
        if CHECK_ONLY or not rec["orig_solved"]:
            status = f"SOLVED ({rec['orig_stars']} stars)" if rec["orig_solved"] else "original not solved, left out"
        else:
            status = " | ".join(f"{lv}: noisy {'ok' if rec[f'{lv}_noisy_agree'] else '--'}"
                                f" denoised {'ok' if rec[f'{lv}_den_agree'] else '--'}" for lv in LEVELS)
        print(f"  [{k + 1}/{len(paths)}] {p.name}: {status}  ({time.time() - t:.0f}s)")
    n0 = sum(r["orig_solved"] for r in rows)
    if CHECK_ONLY:
        print(f"[{name}] the solver works on {n0} of {len(rows)} original photos (no noise).")
        return None
    cols = csv_columns(bool(truth))
    with open(out_dir / "solver_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    rows = read_results(out_dir / "solver_results.csv")
    text = summary_text(name, rows)
    (out_dir / "solver_summary.md").write_text(text)
    print("\n" + text)
    if n0 < 20:
        print(f"[{name}] only {n0} photos solved on the original: the percentages are very uncertain. Add more photos.")
    names = pick_examples(rows)
    if names and EXAMPLE_LEVEL in LEVELS:
        print(f"[{name}] saving {len(names)} example pictures ({EXAMPLE_LEVEL} noise)")
        save_examples([all_fits[n] for n in names], index, denoise_fn, out_dir / "examples")
    return rows

def load_denoiser():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for f in ("hygdata_v41.csv", "ConstellationLines.csv"):
        if not (HERE / f).exists():
            raise SystemExit(f"Cannot find {f} in {HERE}")
    if WEIGHTS_NAME:
        weights = HERE / WEIGHTS_NAME
    else:
        found = sorted(HERE.glob("epoch_best_loss*.pth"), key=lambda p: p.stat().st_mtime)
        weights = found[-1] if found else None
    if weights is None or not weights.exists():
        raise SystemExit(f"No weights file (epoch_best_loss*.pth) found in {HERE}")
    model = Unet().to(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()
    return (lambda x: denoise_float(model, x, device)), device, weights

def main():
    t0 = time.time()
    if PLOT_ONLY:
        results = {n: read_results(HERE / f"solver_results_{n}" / "solver_results.csv")
                   for n in SETS if (HERE / f"solver_results_{n}" / "solver_results.csv").exists()}
        plot_comparison(results)
        return

    denoise_fn, device, weights = load_denoiser()
    print(f"device {device} | weights {weights.name} | levels {list(LEVELS)}")
    index = ps.build_index()

    results = {}
    for name, folder in SETS.items():
        rows = run_set(name, folder, index, denoise_fn)
        if rows:
            results[name] = rows
    if results:
        plot_comparison(results)
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
