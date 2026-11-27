"""Collect benchmark samples of one prompt style into a captioned LoRA training folder.

    python scripts/build_train_set.py --from artifacts/benchmark/prompt_styles artifacts/benchmark/modes --style optimized --out data/train

Each sample is named `<category>_<k>.png` inside a run folder whose name contains the prompt
style; the caption is the plain scene description for that category.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from worldgen.data import write_captions
from worldgen.prompts import SCENE_CATEGORIES, caption_for


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from", dest="sources", nargs="+", required=True, help="benchmark output folders")
    p.add_argument("--style", default="optimized")
    p.add_argument("--out", default="data/train")
    p.add_argument("--exclude-mode", nargs="*", default=["none"], help="skip runs of these control modes")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    captions: dict[str, str] = {}
    for src in args.sources:
        for run_dir in sorted(Path(src).iterdir()):
            if not run_dir.is_dir() or f"-{args.style}-" not in run_dir.name:
                continue
            if any(run_dir.name.startswith(f"{m}-") for m in args.exclude_mode):
                continue
            for img in sorted(run_dir.glob("*.png")):
                category = img.stem.rsplit("_", 1)[0]
                if category not in SCENE_CATEGORIES:
                    continue
                name = f"{run_dir.name}__{img.name}"
                shutil.copy(img, out / name)
                captions[name] = caption_for(category)
    write_captions(out, captions)
    print(f"{len(captions)} captioned images in {out}")


if __name__ == "__main__":
    main()
