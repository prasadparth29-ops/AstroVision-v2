"""
Output: printed table + evaluation_results.csv + evaluation_results.md (paste into README),
plus 5 example pictures (noisy | denoised, with PSNR) in the folder 256_test/.
Needs: torch, torchmetrics, opencv-python, numpy, pillow
"""
import csv
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torchmetrics.functional.image import structural_similarity_index_measure

DATASET_FOLDER = "astrovision_dataset"
TEST_SUBFOLDER = "test_data"
VAL_SUBFOLDER = "validation_data"
WEIGHTS_NAME = "epoch_best_loss313.pth"

LEVELS = {"light": (120.0, 0.005), "medium": (60.0, 0.015), "heavy": (30.0, 0.03)}#(scale,sigma)
SEED = 0

NLM_H_GRID = (3, 5, 8, 12, 16, 20, 30, 40)#strengths
NLM_TUNE_IMAGES = 60
NLM_DEFAULT_H = 1#if no validation folder
BATCH = 16

EXAMPLE_FOLDER = "256_test"
EXAMPLE_LEVEL = "heavy"
EXAMPLE_COUNT = 5
EXAMPLE_INDICES = None
EXAMPLE_GAIN = 1.0

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()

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

def load_folder(folder, limit=None):
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if limit:
        paths = paths[:limit]
    if not paths:
        raise SystemExit(f"No images in {folder}")
    imgs = [torch.from_numpy(np.array(Image.open(p).convert("RGB"))).permute(2, 0, 1).float() / 255
            for p in paths]
    if len({tuple(t.shape) for t in imgs}) != 1:
        raise SystemExit(f"Images in {folder} do not all have the same size")
    return torch.stack(imgs), [p.name for p in paths]


def add_noise(clean, scale, sigma, seed0):
    out = torch.empty_like(clean)
    for i in range(len(clean)):
        g = torch.Generator().manual_seed(seed0 * 100003 + i)
        shot = torch.poisson(clean[i] * scale, generator=g) / scale
        read = torch.randn(clean[i].shape, generator=g) * sigma
        out[i] = (shot + read).clamp(0, 1)
    return out


def psnr_each(a, b):
    mse = ((a - b) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


def psnr_mean(a, b):
    return psnr_each(a, b).mean().item()


def ssim_mean(a, b, bs=32):
    total = 0.0
    for i in range(0, len(a), bs):
        x, y = a[i:i + bs], b[i:i + bs]
        total += structural_similarity_index_measure(x, y, data_range=1.0).item() * len(x)
    return total / len(a)


def run_model(model, x, device):
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), BATCH):
            outs.append(model(x[i:i + BATCH].to(device)).clamp(0, 1).cpu())
    return torch.cat(outs)


def run_nlm(x, h):
    outs = []
    for img in x:
        bgr = cv2.cvtColor((img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        den = cv2.fastNlMeansDenoisingColored(bgr, None, h, h, 7, 21)
        rgb = cv2.cvtColor(den, cv2.COLOR_BGR2RGB)
        outs.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255)
    return torch.stack(outs)


def tune_nlm(val_clean, scale, sigma):
    noisy = add_noise(val_clean, scale, sigma, SEED + 1)
    scores = {h: psnr_mean(run_nlm(noisy, h), val_clean) for h in NLM_H_GRID}
    best = max(scores, key=scores.get)
    if best in (NLM_H_GRID[0], NLM_H_GRID[-1]):
        print(f"    note: best strength {best} is at the edge of NLM_H_GRID; widen the grid for a fairer baseline")
    return best


def save_examples(noisy, denoised, p_noisy, p_den, names, level, out_dir):
    out_dir.mkdir(exist_ok=True)
    n = len(noisy)
    if EXAMPLE_INDICES:
        idx = [i for i in EXAMPLE_INDICES if 0 <= i < n]
    else:
        idx = sorted(np.random.RandomState(SEED).choice(n, min(EXAMPLE_COUNT, n), replace=False).tolist())
    for k, i in enumerate(idx, 1):
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
        panels = ((axes[0], noisy[i], f"synthetic noise added ({level})\npsnr {float(p_noisy[i]):.1f} dB"),
                (axes[1], denoised[i], f"denoised\npsnr {float(p_den[i]):.1f} dB"))
        for ax, t, title in panels:
            ax.imshow((t.permute(1, 2, 0).numpy() * EXAMPLE_GAIN).clip(0, 1))
            ax.set_title(title, fontsize=11)
            ax.axis("off")
        if EXAMPLE_GAIN != 1:
            fig.text(0.5, 0.01, f"brightened x{EXAMPLE_GAIN:g} for display", ha="center", fontsize=8)
        plt.tight_layout()
        fig.savefig(out_dir / f"result_{k}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  result_{k}.png  <-  {names[i]}")


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = HERE / DATASET_FOLDER
    test_dir, val_dir = root / TEST_SUBFOLDER, root / VAL_SUBFOLDER
    if not test_dir.is_dir():
        raise SystemExit(f"Cannot find {test_dir}")
    if WEIGHTS_NAME:
        weights = HERE / WEIGHTS_NAME
    else:
        found = sorted(HERE.glob("epoch_best_loss*.pth"), key=lambda p: p.stat().st_mtime)
        weights = found[-1] if found else None
    if weights is None or not weights.exists():
        raise SystemExit(f"No weights file (epoch_best_loss*.pth) found in {HERE}")

    clean, names = load_folder(test_dir)
    val_clean = load_folder(val_dir, NLM_TUNE_IMAGES)[0] if val_dir.is_dir() else None
    print(f"device {device} | weights {weights.name} | {len(clean)} test images "
          f"({clean.shape[-1]}x{clean.shape[-2]})")
    if val_clean is None:
        print(f"no {VAL_SUBFOLDER} folder: non-local means will use a fixed strength h={NLM_DEFAULT_H}")

    model = Unet().to(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()

    rows = []   # (level, scale, sigma, method, psnr, ssim)
    example = None
    for level, (scale, sigma) in LEVELS.items():
        print(f"\n{level}: Poisson scale {scale:g}, Gaussian sigma {sigma:g}")
        noisy = add_noise(clean, scale, sigma, SEED)

        h = tune_nlm(val_clean, scale, sigma) if val_clean is not None else NLM_DEFAULT_H
        print(f"  non-local means strength h={h}")

        methods = [("no denoising", noisy),
                   (f"non-local means (h={h})", run_nlm(noisy, h)),
                   ("U-Net (yours)", run_model(model, noisy, device))]
        for name, out in methods:
            p, s = psnr_mean(out, clean), ssim_mean(out, clean)
            rows.append((level, scale, sigma, name, p, s))
            print(f"  {name:26s} psnr {p:6.2f} dB   ssim {s:.4f}")
        if level == EXAMPLE_LEVEL:
            example = (noisy, methods[2][1], level)

    if example is not None:
        e_noisy, e_den, e_level = example
        print(f"\nsaving example pictures ({e_level} noise) to {EXAMPLE_FOLDER}/")
        save_examples(e_noisy, e_den, psnr_each(e_noisy, clean), psnr_each(e_den, clean),
                      names, e_level, HERE / EXAMPLE_FOLDER)
    else:
        print(f"\nEXAMPLE_LEVEL '{EXAMPLE_LEVEL}' is not one of {list(LEVELS)}: no example pictures saved")

    n = len(clean)
    with open(HERE / "evaluation_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "poisson_scale", "gaussian_sigma", "method", "psnr_db", "ssim", "n_images"])
        for lv, sc, sg, m, p, s in rows:
            w.writerow([lv, sc, sg, m, f"{p:.2f}", f"{s:.4f}", n])

    md = [f"Test set: {n} crops ({clean.shape[-1]}x{clean.shape[-2]}), synthetic Poisson + Gaussian noise, fixed seed.",
          "", "| Noise level | Method | PSNR (dB) | SSIM |", "|---|---|---|---|"]
    for lv, sc, sg, m, p, s in rows:
        md.append(f"| {lv} (scale {sc:g}, sigma {sg:g}) | {m} | {p:.2f} | {s:.4f} |")
    (HERE / "evaluation_results.md").write_text("\n".join(md) + "\n")

    print(f"\nsaved evaluation_results.csv and evaluation_results.md in {HERE}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()