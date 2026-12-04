import argparse
import hashlib
from pathlib import Path
import shutil

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def seq_id_from_stem(stem: str) -> str:
    # Strip trailing frame/crop counters like _00123 or _0_45
    parts = stem.split("_")
    while len(parts) > 2 and parts[-1].isdigit():
        parts.pop()
    return "_".join(parts) if parts else stem


def main() -> None:
    parser = argparse.ArgumentParser(description="Split classifier crops by sequence/source without frame leakage")
    parser.add_argument("--src-root", type=Path, default=Path("dataset/classifier"))
    parser.add_argument("--out-root", type=Path, default=Path("dataset/classifier_grouped"))
    parser.add_argument("--classes", nargs="+", default=["bird", "clutter", "drone"])
    args = parser.parse_args()

    for cls in args.classes:
        files = []
        for sub in ("train", "val", "test"):
            d = args.src_root / sub / cls
            if d.exists():
                files.extend([p for p in sorted(d.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXTS])

        seq_map: dict[str, list[Path]] = {}
        for f in files:
            seq_map.setdefault(seq_id_from_stem(f.stem), []).append(f)

        counts = {"train": 0, "val": 0, "test": 0}
        for seq_key, items in seq_map.items():
            h = int(hashlib.md5(f"{cls}:{seq_key}".encode("utf-8")).hexdigest(), 16) % 100
            split = "train" if h < 75 else ("val" if h < 90 else "test")
            out_dir = args.out_root / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx, src in enumerate(items):
                shutil.copy2(src, out_dir / f"{seq_key}_{idx}{src.suffix.lower()}")
                counts[split] += 1

        print(f"[{cls}] sequences={len(seq_map)} -> {counts}")


if __name__ == "__main__":
    main()
