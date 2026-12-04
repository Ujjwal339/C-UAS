import random
from pathlib import Path
import cv2

SERAPHIM_ROOT = Path("dataset/seraphim")
RAW_BIRD_ROOT = Path("dataset/raw_birds")       # Optional: raw_birds/{train,val,test}
RAW_CLUTTER_ROOT = Path("dataset/raw_clutter") # Optional: raw_clutter/{train,val,test}
OUT_ROOT = Path("dataset/classifier")

CROP_SIZE = 128
PAD_RATIO = 0.25
MAX_DRONE_PER_SPLIT = {"train": 10000, "val": 2000, "test": 2000}
MAX_BG_PER_SPLIT = {"train": 10000, "val": 2000, "test": 2000}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def box_overlaps(a, b) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


def find_seraphim_pairs():
    """Match images in seraphim train/test batch_001 with their corresponding .txt labels."""
    pairs = []
    for split, target_split in [("train", "train"), ("test", "val")]:
        img_dir = SERAPHIM_ROOT / split / "images" / "batch_001"
        if not img_dir.exists():
            img_dir = SERAPHIM_ROOT / split / "images"
        if not img_dir.exists():
            continue

        label_lookup = {}
        lbl_root = SERAPHIM_ROOT / split / "labels"
        if lbl_root.exists():
            for txt in lbl_root.rglob("*.txt"):
                label_lookup[txt.stem] = txt

        for img_path in sorted(img_dir.rglob("*")):
            if img_path.suffix.lower() in IMG_EXTS:
                pairs.append((target_split, img_path, label_lookup.get(img_path.stem)))
    return pairs


def extract_seraphim_crops(seed: int = 42):
    rng = random.Random(seed)
    for split in ["train", "val", "test"]:
        for cls in ["drone", "bird", "clutter"]:
            (OUT_ROOT / split / cls).mkdir(parents=True, exist_ok=True)

    counts = {s: {"drone": 0, "clutter": 0} for s in ["train", "val", "test"]}
    pairs = find_seraphim_pairs()
    rng.shuffle(pairs)

    for split, img_path, lbl_path in pairs:
        if counts[split]["drone"] >= MAX_DRONE_PER_SPLIT[split] and counts[split]["clutter"] >= MAX_BG_PER_SPLIT[split]:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        boxes = []
        if lbl_path and lbl_path.exists():
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    _, xc, yc, bw, bh = map(float, parts[:5])
                    x1 = max(0, int((xc - bw / 2.0) * w))
                    y1 = max(0, int((yc - bh / 2.0) * h))
                    x2 = min(w, int((xc + bw / 2.0) * w))
                    y2 = min(h, int((yc + bh / 2.0) * h))
                    if x2 > x1 and y2 > y1:
                        boxes.append((x1, y1, x2, y2))

        # 1. Drone crops with context padding
        for idx, (x1, y1, x2, y2) in enumerate(boxes):
            if counts[split]["drone"] >= MAX_DRONE_PER_SPLIT[split]:
                break
            bw, bh = x2 - x1, y2 - y1
            if bw < 6 or bh < 6:
                continue
            px, py = int(bw * PAD_RATIO), int(bh * PAD_RATIO)
            crop = img[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]
            if crop.size == 0:
                continue
            resized = cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR)
            out_file = OUT_ROOT / split / "drone" / f"{img_path.stem}_{idx}.jpg"
            cv2.imwrite(str(out_file), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            counts[split]["drone"] += 1

        # 2. Clutter crops with zero overlap against ground-truth drone boxes
        if counts[split]["clutter"] < MAX_BG_PER_SPLIT[split] and w > 96 and h > 96:
            for _ in range(5):
                side = rng.randint(32, min(160, w - 1, h - 1))
                rx1 = rng.randint(0, w - side)
                ry1 = rng.randint(0, h - side)
                cand = (rx1, ry1, rx1 + side, ry1 + side)
                if not any(box_overlaps(cand, gb) for gb in boxes):
                    crop = img[ry1:ry1 + side, rx1:rx1 + side]
                    resized = cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR)
                    out_file = OUT_ROOT / split / "clutter" / f"{img_path.stem}_bg{counts[split]['clutter']}.jpg"
                    cv2.imwrite(str(out_file), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    counts[split]["clutter"] += 1
                    break

    for split in ["train", "val", "test"]:
        print(f"[SERAPHIM -> {split}] drone={counts[split]['drone']}, clutter={counts[split]['clutter']}")


def normalize_raw_folder(raw_root: Path, target_class: str):
    """Resize images from raw_root/{train,val,test} into 128x128 classifier crops."""
    if not raw_root.exists():
        print(f"[SKIP] {raw_root} does not exist yet.")
        return
    for split in ["train", "val", "test"]:
        src_dir = raw_root / split
        dst_dir = OUT_ROOT / split / target_class
        dst_dir.mkdir(parents=True, exist_ok=True)
        if not src_dir.exists():
            continue
        saved = 0
        for p in sorted(src_dir.rglob("*")):
            if p.suffix.lower() not in IMG_EXTS:
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            resized = cv2.resize(img, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(str(dst_dir / f"{p.stem}_{saved}.jpg"), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            saved += 1
        print(f"[{target_class.upper()} -> {split}] normalized {saved} images.")


if __name__ == "__main__":
    extract_seraphim_crops()
    normalize_raw_folder(RAW_BIRD_ROOT, "bird")
    normalize_raw_folder(RAW_CLUTTER_ROOT, "clutter")
