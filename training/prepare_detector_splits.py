import argparse
import hashlib
from pathlib import Path
import shutil

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sequence_key(img_path: Path) -> str:
    """Group frames by parent folder or clip prefix before frame index."""
    stem = img_path.stem
    # Common patterns: clip01_000123 or seqA-frame_0045
    for sep in ("_frame", "-frame", "_img", "-img", "_"):
        if sep in stem:
            prefix = stem.rsplit(sep, 1)[0]
            if len(prefix) >= 3:
                return f"{img_path.parent.name}:{prefix}"
    return f"{img_path.parent.name}:{stem[:8]}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Carve source/sequence-grouped val split from train")
    parser.add_argument("--train-images", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("dataset/detector_split"))
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--nc", type=int, default=1)
    parser.add_argument("--names", nargs="+", default=["drone"])
    args = parser.parse_args()

    imgs = [p for p in sorted(args.train_images.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXTS]
    assert imgs, f"No images found under {args.train_images}"

    # Group by sequence/source key so frames from the same sequence stay together
    groups: dict[str, list[Path]] = {}
    for p in imgs:
        groups.setdefault(sequence_key(p), []).append(p)

    val_keys = set()
    for key in sorted(groups.keys()):
        bucket = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % 1000
        if bucket < int(args.val_ratio * 1000):
            val_keys.add(key)

    copied = {"train": 0, "val": 0}
    for key, paths in groups.items():
        split = "val" if key in val_keys else "train"
        for src_img in paths:
            rel = src_img.relative_to(args.train_images)
            dst_img = args.out_root / "images" / split / rel
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_img, dst_img)

            src_lbl = (args.train_labels / rel).with_suffix(".txt")
            dst_lbl = (args.out_root / "labels" / split / rel).with_suffix(".txt")
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)
            if src_lbl.exists():
                shutil.copy2(src_lbl, dst_lbl)
            else:
                dst_lbl.write_text("", encoding="utf-8")
            copied[split] += 1

    yaml_path = args.out_root / "data.yaml"
    names_str = "[" + ", ".join(f"'{n}'" for n in args.names) + "]"
    yaml_path.write_text(
        f"path: .\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {args.nc}\n"
        f"names: {names_str}\n",
        encoding="utf-8",
    )
    print(f"Sequences: {len(groups)} | val_sequences: {len(val_keys)} | copied: {copied} | wrote {yaml_path}")


if __name__ == "__main__":
    main()
