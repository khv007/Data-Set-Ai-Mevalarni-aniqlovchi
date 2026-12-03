"""Dataset preparation helper for MevaAI.

Organizes downloaded Kaggle/VegFru/Fruits-360/custom fruit folders into:
  ml/data/train/<catalog_id>/...
  ml/data/val/<catalog_id>/...
  ml/data/test/<catalog_id>/...

Usage:
  uv run python ml/prepare_dataset.py --source path/to/raw_dataset
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT_DIR / "backend" / "data" / "fruits_catalog.json"
DEFAULT_OUT = ROOT_DIR / "ml" / "data"

# Common folder name aliases from Fruits-360 / Kaggle datasets -> catalog IDs
FOLDER_ALIASES: dict[str, str] = {
    "apple granny smith": "apple_granny_smith",
    "granny smith": "apple_granny_smith",
    "apple red 1": "apple_red_delicious",
    "apple red 2": "apple_red_delicious",
    "apple red delicious": "apple_red_delicious",
    "red delicious": "apple_red_delicious",
    "apple golden 1": "apple_golden_delicious",
    "apple golden 2": "apple_golden_delicious",
    "apple golden delicious": "apple_golden_delicious",
    "golden delicious": "apple_golden_delicious",
    "apple gala": "apple_gala",
    "gala": "apple_gala",
    "apple fuji": "apple_fuji",
    "fuji": "apple_fuji",
    "apple pink lady": "apple_pink_lady",
    "pink lady": "apple_pink_lady",
    "cripps pink": "apple_pink_lady",
    "apple honeycrisp": "apple_honeycrisp",
    "honeycrisp": "apple_honeycrisp",
    "apple semerenko": "apple_semerenko",
    "renet simirenko": "apple_semerenko",
    "pear": "pear_yellow",
    "pear williams": "pear_yellow",
    "pear green": "pear_green",
    "pear asian": "pear_asian",
    "grape white": "grape_green",
    "grape green": "grape_green",
    "grape black": "grape_black",
    "grape red": "grape_red",
    "orange": "orange_navel",
    "blood orange": "orange_blood",
    "mandarin": "mandarin",
    "tangerine": "mandarin",
    "clementine": "mandarin",
    "lemon": "lemon",
    "lime": "lime",
    "grapefruit": "grapefruit",
    "pomegranate": "pomegranate",
    "quince": "quince",
    "persimmon": "persimmon",
    "kaki": "persimmon",
    "fig": "fig",
    "peach": "peach",
    "nectarine": "nectarine",
    "apricot": "apricot",
    "plum": "plum",
    "cherry": "cherry_sweet",
    "cherry sour": "cherry_sour",
    "strawberry": "strawberry",
    "raspberry": "raspberry",
    "blueberry": "blueberry",
    "banana": "banana",
    "watermelon": "watermelon",
    "cantaloupe": "melon_cantaloupe",
    "melon": "melon_uzbek_torpedo",
    "pineapple": "pineapple",
    "kiwi": "kiwi",
    "mango": "mango",
    "avocado": "avocado",
    "coconut": "coconut",
    "papaya": "papaya",
    "dragon fruit": "dragon_fruit",
    "pitaya": "dragon_fruit",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def init_empty_skeleton(out_dir: Path) -> None:
    with CATALOG_PATH.open("r", encoding="utf-8") as f:
        catalog = json.load(f)
    for split in ("train", "val", "test"):
        for item in catalog:
            (out_dir / split / item["id"]).mkdir(parents=True, exist_ok=True)
    print(f"Created empty train/val/test folders for {len(catalog)} varieties in: {out_dir}")


def split_dataset(
    source_dir: Path,
    out_dir: Path,
    val_ratio: float = 0.15,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> None:
    with CATALOG_PATH.open("r", encoding="utf-8") as f:
        valid_ids = {item["id"] for item in json.load(f)}

    rng = random.Random(seed)
    copied_total = 0

    for folder in sorted(source_dir.iterdir()):
        if not folder.is_dir():
            continue
        raw_name = folder.name.strip().lower().replace("_", " ").replace("-", " ")
        target_id = folder.name if folder.name in valid_ids else FOLDER_ALIASES.get(raw_name)
        if not target_id or target_id not in valid_ids:
            print(f"[SKIP] '{folder.name}' catalog IDs bilan mos kelmadi")
            continue

        images = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        if not images:
            continue

        rng.shuffle(images)
        n = len(images)
        n_test = max(1, int(n * test_ratio)) if n >= 10 else 0
        n_val = max(1, int(n * val_ratio)) if n >= 5 else 0

        splits = {
            "test": images[:n_test],
            "val": images[n_test : n_test + n_val],
            "train": images[n_test + n_val :],
        }

        for split_name, files in splits.items():
            dest_dir = out_dir / split_name / target_id
            dest_dir.mkdir(parents=True, exist_ok=True)
            for idx, src in enumerate(files):
                dest = dest_dir / f"{folder.name}_{idx:05d}{src.suffix.lower()}"
                shutil.copy2(src, dest)
                copied_total += 1

        print(f"[OK] {folder.name} -> {target_id}: {n} ta rasm")

    print(f"\nJami {copied_total} ta rasm {out_dir} papkasiga taqsimlandi.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare fruit dataset splits for MevaAI")
    parser.add_argument("--source", type=Path, default=None, help="Raw dataset root containing class folders")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory for train/val/test")
    parser.add_argument("--init-only", action="store_true", help="Only create empty folders for all catalog varieties")
    args = parser.parse_args()

    if args.init_only or args.source is None:
        init_empty_skeleton(args.out)
    else:
        split_dataset(args.source, args.out)


if __name__ == "__main__":
    main()
