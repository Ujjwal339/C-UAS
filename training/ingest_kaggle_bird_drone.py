import hashlib
from pathlib import Path
import cv2

RAW_ROOT = Path("dataset/raw_kaggle")
OUT_ROOT = Path("dataset/classifier")
CROP_SIZE = 128
PAD_RATIO = 0.20
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def deterministic_split(stem: str) -> str:
    h = int(hashlib.md5(stem.encode("utf-8")).hexdigest(), 16) % 100
    if h < 80:
        return "train"
    if h < 90:
        return "val"
    return "test"


def infer_class_from_path(path: Path) -> str | None:
    parts = [p.lower() for p in path.parts]
    for token in reversed(parts):
        if token in {"bird", "birds", "bt"}:
            return "bird"
        if token in {"drone", "drones", "dt"}:
            return "drone"
    return None


def infer_split_from_path(path: Path) -> str | None:
    parts = [p.lower() for p in path.parts]
    for token in parts:
        if token in {"train", "training"}:
            return "train"
        if token in {"val", "valid", "validation"}:
            return "val"
        if token in {"test", "testing"}:
            return "test"
    return None


def save_crop(img, box, out_file: Path) -> bool:
    h, w = img.shape[:2]
    if box is None:
        resized = cv2.resize(img, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR)
    else:
        x1, y1, x2, y2 = box
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        px, py = int(bw * PAD_RATIO), int(bh * PAD_RATIO)
        crop = img[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]
        if crop.size == 0:
            return False
        resized = cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(out_file), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def ingest_folder_classified(counts: dict):
    """Handle datasets organized as <split>/<class>/*.jpg or <class>/*.jpg."""
    base = RAW_ROOT / "saoodsarwar"
    if not base.exists():
        return
    for img_path in sorted(base.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
            continue
        cls_name = infer_class_from_path(img_path)
        if cls_name is None:
            continue
        split = infer_split_from_path(img_path) or deterministic_split(img_path.stem)
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        out_file = OUT_ROOT / split / cls_name / f"saood_{img_path.stem}_{counts[split][cls_name]}.jpg"
        if save_crop(img, None, out_file):
            counts[split][cls_name] += 1


def ingest_yolo_dataset(counts: dict):
    """Handle datasets organized as Dataset/{train,valid,test}/{images,labels}."""
    ds_root = RAW_ROOT / "stealthknight" / "Dataset"
    if not ds_root.exists():
        return

    # Optional class mapping if data.yaml or classes.txt is present
    id_to_class = {}
    for candidate in [RAW_ROOT / "stealthknight" / "data.yaml", ds_root / "data.yaml"]:
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line and line[0].isdigit() and ":" in line:
                    idx_str, name = line.split(":", 1)
                    name_clean = name.strip().strip("'\"").lower()
                    if "bird" in name_clean:
                        id_to_class[int(idx_str.strip())] = "bird"
                    elif "drone" in name_clean:
                        id_to_class[int(idx_str.strip())] = "drone"

    for split_dir in sorted(ds_root.iterdir()):
        if not split_dir.is_dir():
            continue
        split = infer_split_from_path(split_dir)
        if split is None:
            continue
        img_dir = split_dir / "images"
        lbl_dir = split_dir / "labels"
        if not img_dir.exists():
            continue

        for img_path in sorted(img_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            lbl_path = lbl_dir / f"{img_path.stem}.txt"

            boxes_by_class = []
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(float(parts[0]))
                    xc, yc, bw, bh = map(float, parts[1:5])
                    cls_name = id_to_class.get(cls_id)
                    if cls_name is None:
                        # Fallback convention: 0 -> bird or drone; default to drone if unlabeled
                        cls_name = "drone" if cls_id == 0 else "bird"
                    x1 = max(0, int((xc - bw / 2.0) * w))
                    y1 = max(0, int((yc - bh / 2.0) * h))
                    x2 = min(w, int((xc + bw / 2.0) * w))
                    y2 = min(h, int((yc + bh / 2.0) * h))
                    if x2 > x1 and y2 > y1:
                        boxes_by_class.append((cls_name, (x1, y1, x2, y2)))

            for idx, (cls_name, box) in enumerate(boxes_by_class):
                out_file = OUT_ROOT / split / cls_name / f"stealth_{img_path.stem}_{idx}_{counts[split][cls_name]}.jpg"
                if save_crop(img, box, out_file):
                    counts[split][cls_name] += 1


def main():
    counts = {s: {"bird": 0, "drone": 0} for s in ["train", "val", "test"]}
    ingest_folder_classified(counts)
    ingest_yolo_dataset(counts)

    for split in ["train", "val", "test"]:
        print(f"[{split}] bird={counts[split]['bird']}, drone={counts[split]['drone']}")


if __name__ == "__main__":
    main()
