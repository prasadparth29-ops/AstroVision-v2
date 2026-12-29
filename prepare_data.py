print("script started")
import csv
import random
import shutil
from pathlib import Path

from PIL import Image

DATA_ROOT = Path("AstroSmartphoneDataset")
OUT_ROOT = Path("astrovision_dataset")
SEED = 42
VAL_FRAC = 0.10
TEST_FRAC = 0.10
TILE = 256
BLOCK_SIZE = 25
USE_HIGH_RES = True
IMG_EXTS = {".jpg", ".jpeg", ".png"}

def list_images(root):
    files = []
    for p in root.rglob("*"):
        if not (p.is_file() and p.suffix.lower() in IMG_EXTS):
            continue
        if not USE_HIGH_RES and any("high-res" in part.lower()
                                    for part in p.relative_to(root).parts):
            continue
        files.append(p)
    return sorted(files)

def is_usable(path):
    try:
        with Image.open(path) as img:
            w, h = img.size
        with Image.open(path) as img:
            img.verify()
        return w >= TILE and h >= TILE
    except Exception:
        return False


def make_groups(files):
    by_folder = {}
    for p in files:
        by_folder.setdefault(p.parent, []).append(p)
    groups = []
    for folder in sorted(by_folder):
        items = sorted(by_folder[folder])
        if len(items) <= 2 * BLOCK_SIZE:
            groups.append(items)
        else:
            for i in range(0, len(items), BLOCK_SIZE):
                groups.append(items[i:i + BLOCK_SIZE])
    return groups


def split_groups(groups, n_total, rng):
    order = list(range(len(groups)))
    rng.shuffle(order)
    target_val = round(VAL_FRAC * n_total)
    target_test = round(TEST_FRAC * n_total)
    train, val, test = [], [], []
    for gi in order:
        if len(val) < target_val:
            val.extend(groups[gi])
        elif len(test) < target_test:
            test.extend(groups[gi])
        else:
            train.extend(groups[gi])
    for lst in (train, val, test):
        rng.shuffle(lst)
    return train, val, test


def save_random_crop(src, dst, rng):
    with Image.open(src) as img:
        img = img.convert("RGB")
        w, h = img.size
        if w < TILE or h < TILE:
            return None
        x = rng.randint(0, w - TILE)
        y = rng.randint(0, h - TILE)
        img.crop((x, y, x + TILE, y + TILE)).save(dst)
    return x, y


def main():
    if not DATA_ROOT.exists():
        raise SystemExit(f"Cannot find '{DATA_ROOT}'. Run this next to that folder.")
    if OUT_ROOT.exists():
        raise SystemExit(f"'{OUT_ROOT}' already exists. Delete or rename it first.")
    files = list_images(DATA_ROOT)
    if not files:
        raise SystemExit("No images found.")
    bad = [p for p in files if not is_usable(p)]
    if bad:
        print(f"Leaving out {len(bad)} unreadable or too-small image(s):")
        for p in bad:
            print(f"  {p.relative_to(DATA_ROOT)}")
        bad_set = set(bad)
        files = [p for p in files if p not in bad_set]
    per_folder = {}
    for p in files:
        per_folder.setdefault(p.parent, []).append(p)
    print(f"Found {len(files)} images in {len(per_folder)} folder(s):")
    for folder in sorted(per_folder):
        names = sorted(q.name for q in per_folder[folder])
        print(f"  {folder.relative_to(DATA_ROOT)}: {len(names)} images, e.g. {names[:2]}")
    groups = make_groups(files)
    rng = random.Random(SEED)
    train, val, test = split_groups(groups, len(files), rng)
    print(f"\n{len(groups)} blocks -> train {len(train)} | val {len(val)} | test {len(test)} photos")
    for name in ("training_data", "validation_data", "test_data"):
        (OUT_ROOT / name).mkdir(parents=True)
    manifest = [("split", "new_name", "source", "crop_x", "crop_y")]
    skipped = []
    for i, src in enumerate(train):
        new_name = f"truth_{i}{src.suffix.lower()}"
        shutil.copyfile(src, OUT_ROOT / "training_data" / new_name)
        manifest.append(("train", new_name, src.relative_to(DATA_ROOT).as_posix(), "", ""))
        if (i + 1) % 500 == 0:
            print(f"  copied {i + 1}/{len(train)} training images")
    for split, folder, items in (("val", "validation_data", val), ("test", "test_data", test)):
        n = 0
        for src in items:
            new_name = f"truth_{n}.png"
            try:
                pos = save_random_crop(src, OUT_ROOT / folder / new_name, rng)
            except Exception as e:
                skipped.append((src, str(e)))
                continue
            if pos is None:
                skipped.append((src, f"smaller than {TILE}px"))
                continue
            manifest.append((split, new_name, src.relative_to(DATA_ROOT).as_posix(), pos[0], pos[1]))
            n += 1
        print(f"  {folder}: {n} crops")
    with open(OUT_ROOT / "split_manifest.csv", "w", newline="") as f:
        csv.writer(f).writerows(manifest)
    if skipped:
        print(f"\nSkipped {len(skipped)} image(s):")
        for src, why in skipped:
            print(f"  {src}: {why}")
    print(f"\nDone. Upload these three folders to Kaggle:\n"
        f"  {OUT_ROOT / 'training_data'}\n  {OUT_ROOT / 'validation_data'}\n  {OUT_ROOT / 'test_data'}")


if __name__ == "__main__":
    main()