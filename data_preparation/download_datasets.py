#!/usr/bin/env python
"""Setup script: download all required datasets for SEG-ATP.

Datasets are stored in two formats:
  - STP: HuggingFace Arrow cache (loaded via load_dataset with cache_dir)
  - LeanWorkbook, Numina: save_to_disk format (loaded via load_from_disk)

Usage:
    python download_datasets.py
    python download_datasets.py --data_dir /path/to/data
    python download_datasets.py --only stp
"""

import argparse
from pathlib import Path
from datasets import load_dataset, DatasetDict

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = str(REPO_ROOT / "data" / "raw_datasets")

DATASETS = {
    "stp": {
        "hf_path": "kfdong/STP_Lean_0320",
        "hf_split": "train",
        "local_dir": "STP_Lean_0320",
        "format": "cache_dir",
    },
    "leanworkbook": {
        "hf_path": "Goedel-LM/Lean-workbook-proofs",
        "hf_split": "train",
        "local_dir": "Lean-workbook-proofs",
        "format": "save_to_disk",
    },
    "numina": {
        "hf_path": "AI-MO/NuminaMath-LEAN",
        "hf_split": "train",
        "local_dir": "NuminaMath-LEAN",
        "format": "save_to_disk",
    },
}


def download_cache_dir(name: str, config: dict, data_dir: Path) -> None:
    """Download via load_dataset with cache_dir (STP)."""
    cache_path = data_dir / config["local_dir"]
    if cache_path.exists() and any(cache_path.iterdir()):
        print(f"[{name}] Cache already exists at {cache_path}, skipping.")
        return

    print(f"[{name}] Downloading {config['hf_path']} (split={config['hf_split']}) ...")
    load_dataset(
        path=config["hf_path"],
        split=config["hf_split"],
        cache_dir=str(cache_path),
    )
    print(f"[{name}] Cached to {cache_path}")


def download_save_to_disk(name: str, config: dict, data_dir: Path) -> None:
    """Download via load_dataset + save_to_disk (LeanWorkbook, Numina).

    Wraps the Dataset in a DatasetDict so load_from_disk(path)["train"] works.
    """
    save_path = data_dir / config["local_dir"]
    if save_path.exists():
        print(f"[{name}] Already exists at {save_path}, skipping.")
        return

    print(f"[{name}] Downloading {config['hf_path']} (split={config['hf_split']}) ...")
    ds = load_dataset(config["hf_path"], split=config["hf_split"])
    DatasetDict({"train": ds}).save_to_disk(str(save_path))
    print(f"[{name}] Saved to {save_path} ({len(ds)} examples)")


def main():
    parser = argparse.ArgumentParser(description="Download datasets for SEG-ATP")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help=f"Directory to store datasets (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--only",
        type=str,
        nargs="*",
        choices=list(DATASETS.keys()),
        help="Only download specific datasets",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    names = args.only if args.only else list(DATASETS.keys())

    for name in names:
        config = DATASETS[name]
        if config["format"] == "cache_dir":
            download_cache_dir(name, config, data_dir)
        else:
            download_save_to_disk(name, config, data_dir)

    print("\nAll datasets ready.")


if __name__ == "__main__":
    main()
