import argparse
from pathlib import Path
import cv2

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def import_split_crops(src_dir: Path, dst_dir: Path, prefix: str, size: int = 128) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted([p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])
    saved = 0
    for idx, img_path in enumerate(imgs):
        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            continue
        # Consistent 128x128 resize for unlabeled full-frame/crop Mavic images
        resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        out_path = dst_dir / f"{prefix}_{idx:05d}.jpg"
        if cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
            saved += 1
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Import unlabeled DJI Mavic train/val images into classifier")
    parser.add_argument("--mavic-train", type=Path, required=True)
    parser.add_argument("--mavic-val", type=Path, required=True)
    parser.add_argument("--cls-root", type=Path, default=Path("dataset/classifier_grouped"))
    args = parser.parse_args()

    n_train = import_split_crops(args.mavic_train, args.cls_root / "train/drone", "mavic_tr")
    n_val = import_split_crops(args.mavic_val, args.cls_root / "val/drone", "mavic_va")
    print(f"Added DJI Mavic drone crops -> train: {n_train}, val: {n_val} (under {args.cls_root})")


if __name__ == "__main__":
    main()
