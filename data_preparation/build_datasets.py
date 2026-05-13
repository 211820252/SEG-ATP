import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import Dict, List


SEED = 42
SHARD_NAME_PATTERN = re.compile(r"^shard_(\d+)\.json$")


def build_prompt(state: str) -> str:
    return f"[GOAL]\n{state}\n[PROOFSTEP]\n"


def list_shard_paths(folder: str) -> List[str]:
    folder_path = Path(folder)
    shard_files = []

    for file in folder_path.iterdir():
        if file.is_file() and SHARD_NAME_PATTERN.match(file.name):
            shard_files.append(str(file))

    def extract_shard_id(path: str) -> int:
        name = os.path.basename(path)
        match = SHARD_NAME_PATTERN.match(name)
        return int(match.group(1))

    shard_files.sort(key=extract_shard_id)
    return shard_files


def load_json(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(data: List[Dict], path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def theorem_to_samples(thm: Dict) -> List[Dict]:
    samples = []
    proof_path = thm.get("proof_path", [])

    for step in proof_path:
        state = step.get("state")
        tactic = step.get("tactics")

        if state == "ProofFinished":
            continue

        if tactic is None:
            theorem_id = thm.get("uuid") or thm.get("problem_id") or thm.get("name") or "<unknown>"
            raise ValueError(
                f"Found non-finished step with tactic=None in theorem={theorem_id}"
            )

        samples.append({
            "instruction": build_prompt(state),
            "input": "",
            "output": tactic,
        })

    return samples


def convert_shards(input_dir: str, output_file: str, shuffle: bool = True, seed: int = SEED) -> None:
    shard_paths = list_shard_paths(input_dir)
    print(f"Found {len(shard_paths)} shards in {input_dir}")

    results = []
    total_theorems = 0
    total_samples = 0

    for shard_path in shard_paths:
        data = load_json(shard_path)
        total_theorems += len(data)

        for thm in data:
            samples = theorem_to_samples(thm)
            results.extend(samples)
            total_samples += len(samples)

    if shuffle:
        random.Random(seed).shuffle(results)

    dump_json(results, output_file)

    print(f"Saved to: {output_file}")
    print(f"Total theorem items: {total_theorems}")
    print(f"Total training samples: {total_samples}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an instruction dataset JSON from segmented proof shards."
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Directory containing shard_*.json files from seg_proof_trajectory.py.",
    )
    parser.add_argument(
        "--output_file",
        required=True,
        help="Output JSON file path.",
    )
    parser.add_argument(
        "--no_shuffle",
        action="store_true",
        help="Keep samples in shard order instead of shuffling.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Random seed used when shuffling.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    convert_shards(
        input_dir=args.input_dir,
        output_file=args.output_file,
        shuffle=not args.no_shuffle,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
