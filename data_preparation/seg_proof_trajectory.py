import argparse
import json
import os
import re
from multiprocessing import Process
from pathlib import Path
from typing import Dict, List, Tuple

import editdistance
from transformers import AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

MODEL_PATH = REPO_ROOT / "model" / "llm_based_atp"

DATASET_PATHS = {
    "stp": {
        "input_dir": DATA_DIR / "stp" / "processed_stp_shards",
        "output_base": DATA_DIR / "stp",
    },
    "leanworkbook": {
        "input_dir": DATA_DIR / "leanworkbook" / "processed_leanworkbook_shards",
        "output_base": DATA_DIR / "leanworkbook",
    },
    "numina": {
        "input_dir": DATA_DIR / "numina" / "processed_numina_shards",
        "output_base": DATA_DIR / "numina",
    },
}

SEG_MODE_DIRS = {
    "num_goals": "num_goals_seg_{dataset}_shards",
    "token": "token_{token_threshold}_seg_{dataset}_shards",
    "tactic_edit_distance": "tactic_edit_distance_{edit_distance_ratio_threshold}_seg_{dataset}_shards",
    "state_edit_distance": "state_edit_distance_{edit_distance_ratio_threshold}_seg_{dataset}_shards",
    "wholeproof": "wholeproof_{dataset}_shards",
}


def parse_goals(state: str) -> Tuple[str, int]:
    raw_goals = state.split("\n\n")
    valid_goals = [g for g in raw_goals if g.strip() and g.count("⊢") == 1]
    assert len(raw_goals) == len(valid_goals), "Some goals are empty or invalid."

    num_goals = len(valid_goals)
    assert num_goals >= 1, "No valid goals found."

    first_goal = raw_goals[0] if raw_goals else ""
    first_goal = re.sub(r"^\s*this.*? : True\n?", "", first_goal, flags=re.MULTILINE)

    return first_goal, num_goals


def append_proof_finished(segments: List[Dict[str, str]]) -> List[Dict[str, str]]:
    segments.append({
        "state": "ProofFinished",
        "tactics": None,
    })
    return segments


def count_effective_segments(segments: List[Dict[str, str]]) -> int:
    return sum(1 for segment in segments if segment.get("state") != "ProofFinished")


def seg_by_num_goals(proof_path: List[Dict[str, str]]) -> List[Dict[str, str]]:
    segmented_proof_path = []
    cur_state = None
    cur_tactics = []
    cur_num_goals = None

    for step in proof_path:
        if step["state"] == "ProofFinished":
            if cur_state:
                segmented_proof_path.append({
                    "state": cur_state,
                    "tactics": "\n".join(cur_tactics),
                })
                append_proof_finished(segmented_proof_path)
                cur_state = None
                cur_tactics = []
                cur_num_goals = None
            break

        _, num_goals = parse_goals(step["state"])

        if cur_state is None:
            cur_state = step["state"]
            cur_num_goals = num_goals

        if num_goals == cur_num_goals:
            cur_tactics.append(step["tactic"])
        else:
            segmented_proof_path.append({
                "state": cur_state,
                "tactics": "\n".join(cur_tactics),
            })
            cur_state = step["state"]
            cur_tactics = [step["tactic"]]
            cur_num_goals = num_goals

    assert cur_state is None, "There are remaining tactics that were not segmented."
    return segmented_proof_path


def seg_by_token(
    tokenizer: AutoTokenizer,
    proof_path: List[Dict[str, str]],
    threshold: int = 64,
) -> List[Dict[str, str]]:
    segmented_proof_path = []
    cur_state = None
    cur_tactics = []
    cur_tactics_tokens = 0

    for step in proof_path:
        if step["state"] == "ProofFinished":
            if cur_state:
                segmented_proof_path.append({
                    "state": cur_state,
                    "tactics": "\n".join(cur_tactics),
                })
                append_proof_finished(segmented_proof_path)
                cur_state = None
                cur_tactics = []
                cur_tactics_tokens = 0
            break

        if cur_state is None:
            cur_state = step["state"]

        tactic_tokens = len(tokenizer.tokenize(step["tactic"]))
        if not cur_tactics or abs(cur_tactics_tokens + tactic_tokens - threshold) <= abs(cur_tactics_tokens - threshold):
            cur_tactics.append(step["tactic"])
            cur_tactics_tokens += tactic_tokens
        else:
            segmented_proof_path.append({
                "state": cur_state,
                "tactics": "\n".join(cur_tactics),
            })
            cur_state = step["state"]
            cur_tactics = [step["tactic"]]
            cur_tactics_tokens = tactic_tokens

    assert cur_state is None, "There are remaining tactics that were not segmented."
    return segmented_proof_path


def seg_by_tactic_edit_distance(
    tokenizer: AutoTokenizer,
    proof_path: List[Dict[str, str]],
    edit_distance_ratio_threshold: float = 0.8,
) -> List[Dict[str, str]]:
    segmented_proof_path = []
    cur_state = None
    cur_tactics = []
    last_tokenized_tactic = None

    for step in proof_path:
        if step["state"] == "ProofFinished":
            if cur_state is not None:
                segmented_proof_path.append({
                    "state": cur_state,
                    "tactics": "\n".join(cur_tactics),
                })
                append_proof_finished(segmented_proof_path)
                cur_state = None
                cur_tactics = []
                last_tokenized_tactic = None
            break

        tokenized_tactic = tokenizer.tokenize(step["tactic"])

        if cur_state is None:
            cur_state = step["state"]
            cur_tactics = [step["tactic"]]
            last_tokenized_tactic = tokenized_tactic
            continue

        dist = editdistance.eval(tokenized_tactic, last_tokenized_tactic)
        max_len = (len(tokenized_tactic) + len(last_tokenized_tactic)) / 2
        dist_ratio = dist / max_len if max_len else 0

        if dist_ratio <= edit_distance_ratio_threshold:
            cur_tactics.append(step["tactic"])
            last_tokenized_tactic = tokenized_tactic
        else:
            segmented_proof_path.append({
                "state": cur_state,
                "tactics": "\n".join(cur_tactics),
            })
            cur_state = step["state"]
            cur_tactics = [step["tactic"]]
            last_tokenized_tactic = tokenized_tactic

    assert cur_state is None, "There are remaining tactics that were not segmented."
    return segmented_proof_path


def seg_by_state_edit_distance(
    tokenizer: AutoTokenizer,
    proof_path: List[Dict[str, str]],
    edit_distance_ratio_threshold: float = 0.8,
) -> List[Dict[str, str]]:
    segmented_proof_path = []
    cur_state = None
    cur_tactics = []
    last_state_tokens = None

    for step in proof_path:
        if step["state"] == "ProofFinished":
            if cur_state:
                segmented_proof_path.append({
                    "state": cur_state,
                    "tactics": "\n".join(cur_tactics),
                })
                append_proof_finished(segmented_proof_path)
                cur_state = None
                cur_tactics = []
                last_state_tokens = None
            break

        tokenized_state = tokenizer.tokenize(step["state"])

        if cur_state is None:
            cur_state = step["state"]
            cur_tactics = [step["tactic"]]
            last_state_tokens = tokenized_state
            continue

        dist = editdistance.eval(tokenized_state, last_state_tokens)
        max_len = (len(tokenized_state) + len(last_state_tokens)) / 2
        dist_ratio = dist / max_len if max_len else 0

        if dist_ratio <= edit_distance_ratio_threshold:
            cur_tactics.append(step["tactic"])
        else:
            segmented_proof_path.append({
                "state": cur_state,
                "tactics": "\n".join(cur_tactics),
            })
            cur_state = step["state"]
            cur_tactics = [step["tactic"]]
            last_state_tokens = tokenized_state

    assert cur_state is None, "There are remaining tactics that were not segmented."
    return segmented_proof_path


def seg_by_wholeproof(proof_path: List[Dict[str, str]]) -> List[Dict[str, str]]:
    assert proof_path[-1]["state"] == "ProofFinished", "The last state should be 'ProofFinished'."
    return [
        {
            "state": proof_path[0]["state"],
            "tactics": "\n".join(step["tactic"] for step in proof_path[:-1]),
        },
        {
            "state": "ProofFinished",
            "tactics": None,
        },
    ]


def filter_theorems(
    theorems: List[Dict],
    dataset: str,
) -> List[Dict]:
    filtered = []
    proof_path_len_range = (1, 1000)

    for theorem in theorems:
        proof_path = theorem.get("proof_path", [])
        if not proof_path:
            continue
        if not (proof_path_len_range[0] <= len(proof_path) <= proof_path_len_range[1]):
            continue

        dedup_proof_path = []
        for step in proof_path:
            if not dedup_proof_path or step["state"] != dedup_proof_path[-1]["state"]:
                dedup_proof_path.append(step)

        if not dedup_proof_path:
            continue
        if not (proof_path_len_range[0] <= len(dedup_proof_path) <= proof_path_len_range[1]):
            continue
        if dedup_proof_path[-1]["state"] != "ProofFinished":
            continue

        if dataset == "stp":
            tag_allowed = {"['statement']", "['conjecture']"}
            if theorem.get("tag") not in tag_allowed:
                continue
            iteration = theorem.get("iteration")
            if iteration is not None and not (0 <= iteration <= 100):
                continue

        theorem = dict(theorem)
        theorem["proof_path"] = dedup_proof_path
        filtered.append(theorem)

    return filtered


def segment_proof_path(
    proof_path: List[Dict[str, str]],
    seg_mode: str,
    tokenizer=None,
    token_threshold: int = 64,
    edit_distance_ratio_threshold: float = 0.8,
) -> List[Dict[str, str]]:
    if seg_mode == "num_goals":
        return seg_by_num_goals(proof_path)
    if seg_mode == "token":
        return seg_by_token(tokenizer, proof_path, threshold=token_threshold)
    if seg_mode == "tactic_edit_distance":
        return seg_by_tactic_edit_distance(
            tokenizer,
            proof_path,
            edit_distance_ratio_threshold=edit_distance_ratio_threshold,
        )
    if seg_mode == "state_edit_distance":
        return seg_by_state_edit_distance(
            tokenizer,
            proof_path,
            edit_distance_ratio_threshold=edit_distance_ratio_threshold,
        )
    if seg_mode == "wholeproof":
        return seg_by_wholeproof(proof_path)
    raise ValueError(f"Unsupported segmentation mode: {seg_mode}")


def get_output_dir(
    dataset: str,
    seg_mode: str,
    output_base: Path,
    token_threshold: int,
    edit_distance_ratio_threshold: float,
) -> Path:
    template = SEG_MODE_DIRS[seg_mode]
    name = template.format(
        dataset=dataset,
        token_threshold=token_threshold,
        edit_distance_ratio_threshold=str(edit_distance_ratio_threshold).replace(".", "_"),
    )
    return output_base / name


def get_shard_path(folder: Path, shard_id: int) -> Path:
    return folder / f"shard_{shard_id}.json"


def count_shard_files(folder: Path) -> Tuple[int, List[int]]:
    pattern = re.compile(r"^shard_(\d+)\.json$")
    shard_ids = []
    for file in folder.iterdir():
        if file.is_file():
            match = pattern.match(file.name)
            if match:
                shard_ids.append(int(match.group(1)))
    return len(shard_ids), sorted(shard_ids)


def worker(
    dataset: str,
    shard_id: int,
    input_dir: str,
    output_dir: str,
    seg_mode: str,
    token_threshold: int,
    edit_distance_ratio_threshold: float,
) -> None:
    try:
        tokenizer = None
        if seg_mode in {"token", "state_edit_distance", "tactic_edit_distance"}:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

        with get_shard_path(Path(input_dir), shard_id).open("r", encoding="utf-8") as f:
            theorems = json.load(f)

        theorems = filter_theorems(
            theorems,
            dataset=dataset,
        )

        results = []
        for theorem in theorems:
            segments = segment_proof_path(
                proof_path=theorem["proof_path"],
                seg_mode=seg_mode,
                tokenizer=tokenizer,
                token_threshold=token_threshold,
                edit_distance_ratio_threshold=edit_distance_ratio_threshold,
            )

            new_theorem = dict(theorem)
            new_theorem["proof_path"] = segments
            new_theorem["num_segments_in_proof"] = count_effective_segments(segments)
            results.append(new_theorem)

        out_path = get_shard_path(Path(output_dir), shard_id)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=4, ensure_ascii=False)

    except Exception as e:
        print(f"Error processing shard {shard_id} ({dataset}, {seg_mode}): {e}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Segment proof paths for STP, LeanWorkbook, or Numina.")
    parser.add_argument("--dataset", choices=["stp", "leanworkbook", "numina"], required=True)
    parser.add_argument(
        "--seg_mode",
        choices=[
            "num_goals",
            "token",
            "tactic_edit_distance",
            "state_edit_distance",
            "wholeproof",
        ],
        default="num_goals",
    )
    parser.add_argument("--input_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--token_threshold", type=int, default=64)
    parser.add_argument("--edit_distance_ratio_threshold", type=float, default=0.8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    defaults = DATASET_PATHS[args.dataset]
    input_dir = Path(args.input_dir) if args.input_dir else defaults["input_dir"]
    output_base = defaults["output_base"]
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else get_output_dir(
            dataset=args.dataset,
            seg_mode=args.seg_mode,
            output_base=output_base,
            token_threshold=args.token_threshold,
            edit_distance_ratio_threshold=args.edit_distance_ratio_threshold,
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    count, shard_ids = count_shard_files(input_dir)
    if count == 0:
        raise FileNotFoundError(f"No shard_*.json files found in {input_dir}")

    workers = args.workers if args.workers is not None else count
    workers = min(workers, count)

    processes = []
    for shard_id in shard_ids[:workers]:
        p = Process(
            target=worker,
            kwargs=dict(
                dataset=args.dataset,
                shard_id=shard_id,
                input_dir=str(input_dir),
                output_dir=str(output_dir),
                seg_mode=args.seg_mode,
                token_threshold=args.token_threshold,
                edit_distance_ratio_threshold=args.edit_distance_ratio_threshold,
            ),
        )
        p.start()
        processes.append((shard_id, p))

    for shard_id, p in processes:
        p.join()
        if p.exitcode != 0:
            print(f"Worker {shard_id} exited with error (exitcode={p.exitcode})")


if __name__ == "__main__":
    main()
