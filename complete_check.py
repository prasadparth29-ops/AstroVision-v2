from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import solver_experiment as ex

ps = ex.ps
HERE = ex.HERE
OUT_FOLDER = "complete_check_results"
LEVEL = ex.EXAMPLE_LEVEL


def psnr(a, b):
    return 10 * np.log10(1.0 / np.mean((a - b) ** 2))


def main():
    denoise_fn, device, weights = ex.load_denoiser()
    print(f"device {device} | weights {weights.name} | noise level: {LEVEL}")
    index = ps.build_index()
    scale, sigma = ex.LEVELS[LEVEL]
    out_dir = HERE / OUT_FOLDER
    out_dir.mkdir(exist_ok=True)

    for name, folder in ex.SETS.items():
        csv_path = HERE / f"solver_results_{name}" / "solver_results.csv"
        if not csv_path.exists():
            print(f"[{name}] {csv_path.name} not found: run solver_experiment.py first, skipped")
            continue
        names = ex.pick_examples(ex.read_results(csv_path))
        paths = sorted(p for p in (HERE / folder).iterdir() if p.suffix.lower() in ex.IMG_EXTS)
        index_of = {p.name: k for k, p in enumerate(paths)}
        print(f"[{name}] {len(names)} photos")

        for n, img_name in enumerate(names, 1):
            rgb = ex.load_image(HERE / folder / img_name)
            h, w = rgb.shape[:2]
            noisy = ex.add_noise(rgb, scale, sigma, ex.SEED * 100003 + index_of[img_name])
            den = denoise_fn(noisy)
            found = ex.solve_one(den, index) #compulsorily denoise

            den_bgr = ex.to_bgr_u8(den)
            if found is not None:
                den_bgr = ps.draw_lines(den_bgr, found[1], found[2], found[3], index)
            panels = [(noisy, f"{LEVEL} noise added (scale {scale:g}, sigma {sigma:g})\npsnr {psnr(noisy, rgb):.1f} dB"),
                    (den, f"denoised\npsnr {psnr(den, rgb):.1f} dB"),
                    (cv2.cvtColor(den_bgr, cv2.COLOR_BGR2RGB),
                    f"constellations mapped ({len(found[0])} stars matched)" if found is not None
                    else "constellations: no fit found")]
            fig, axes = plt.subplots(1, 3, figsize=(21, 7 * h / w + 1.2))
            for ax, (img, title) in zip(axes, panels):
                ax.imshow(np.clip(img, 0, 1) if img.dtype != np.uint8 else img)
                ax.set_title(title, fontsize=12)
                ax.axis("off")
            if found is not None:
                axes[2].scatter(found[0][:, 0], found[0][:, 1], s=80, edgecolors="lime", facecolors="none", linewidth=1.5)
            plt.tight_layout()
            fig.savefig(out_dir / f"{name}_{n}.png", dpi=110, bbox_inches="tight")
            plt.close(fig)
            print(f"  {name}_{n}.png  <-  {img_name}")
    print(f"saved in {out_dir}")


if __name__ == "__main__":
    main()
