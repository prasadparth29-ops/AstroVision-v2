from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

WEIGHTS_NAME =r"epoch_best_loss313.pth"
INPUT_FOLDER = "test_1"
OUTPUT_FOLDER = "test_1_results"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

NOISE_SCALE = 30.0
NOISE_SIGMA = 0.03
SEED = 0

TILE = 512
MARGIN = 64
DISPLAY_GAIN = 1.0
SHOW_FIGURES = True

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


def add_noise(img, seed):
    g = torch.Generator().manual_seed(seed)
    shot = torch.poisson(img * NOISE_SCALE, generator=g) / NOISE_SCALE
    read = torch.randn(img.shape, generator=g) * NOISE_SIGMA
    return (shot + read).clamp(0, 1)


def denoise_image(model, img, device):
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
    return out


def psnr(a, b):
    mse = torch.mean((a - b) ** 2).item()
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)


def save_image(t, path):
    arr = (t.permute(1, 2, 0).numpy() * 255).round().astype("uint8")
    Image.fromarray(arr).save(path)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if WEIGHTS_NAME:
        weights = HERE / WEIGHTS_NAME
    else:
        found = sorted(HERE.glob("epoch_best_loss*.pth"), key=lambda p: p.stat().st_mtime)
        weights = found[-1] if found else None
    if weights is None or not weights.exists():
        raise SystemExit(f"No weights file (epoch_best_loss*.pth) found in {HERE}")

    in_dir = HERE / INPUT_FOLDER
    if not in_dir.is_dir():
        raise SystemExit(f"Cannot find the folder '{INPUT_FOLDER}' next to this script ({HERE})")
    paths = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not paths:
        raise SystemExit(f"No images found in {in_dir}")

    out_dir = HERE / OUTPUT_FOLDER
    out_dir.mkdir(exist_ok=True)

    model = Unet().to(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()
    print(f"device: {device} | weights: {weights.name} | {len(paths)} image(s)")

    for k, p in enumerate(paths):
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        w, h = img.size
        clean = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255
        print(f"  {p.name}: {w}x{h} ...", end=" ", flush=True)

        noisy = add_noise(clean, SEED + k)
        den_noisy = denoise_image(model, noisy, device)
        den_clean = denoise_image(model, clean, device)
        assert den_noisy.shape == clean.shape and den_clean.shape == clean.shape
        print("done")

        save_image(den_noisy, out_dir / f"{p.stem}_denoised_from_noisy.png")
        save_image(noisy, out_dir / f"{p.stem}_noisy.png")

        panels = [[(noisy, f"Input (psnr {psnr(noisy, clean):.1f})"),
                    (den_noisy, f"denoised (psnr {psnr(den_noisy, clean):.1f})")]]

        fig, axes = plt.subplots(1,2, figsize=(12, 12 * h / w + 1))
        t1, title1 = panels[0][0]
        axes[0].imshow((t1 * DISPLAY_GAIN).clamp(0, 1).permute(1, 2, 0).numpy())
        axes[0].set_title(title1, fontsize=10)
        axes[0].axis("off")
        t2, title2 = panels[0][1]
        axes[1].imshow((t2 * DISPLAY_GAIN).clamp(0, 1).permute(1, 2, 0).numpy())
        axes[1].set_title(title2, fontsize=10)
        axes[1].axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / f"{p.stem}_4panel.png", dpi=150, bbox_inches="tight")
        if not SHOW_FIGURES:
            plt.close(fig)

    print(f"saved to {out_dir}")
    if SHOW_FIGURES:
        plt.show()


if __name__ == "__main__":
    main()