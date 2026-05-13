# python process_numina.py --workers 100 --start_shard 0 --save_step 100 --load_prev
import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from multiprocessing import Process, cpu_count
from typing import Dict, List, Tuple

from datasets import Dataset, load_from_disk
from tqdm import tqdm

from dojo import (
    Dojo,
    NormalResult,
    ProofFinished,
    TacticState,
)


DEBUG = False

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

# TODO: set to your local miniF2F-lean4 repository path
LEAN4_REPO_PATH = "/path/to/lean repository"
RAW_NUMINA_PATH = DATA_DIR / "raw_datasets" / "NuminaMath-LEAN"

NUM_SHARDS = 100

PROCESSED_NUMINA_SHARDS_PATH = DATA_DIR / "numina" / "processed_numina_shards"
os.makedirs(PROCESSED_NUMINA_SHARDS_PATH, exist_ok=True)

SHOW_PROGRESS_INTERVAL = 20


def get_shard_path(shard_id: int) -> str:
    return os.path.join(PROCESSED_NUMINA_SHARDS_PATH, f"shard_{shard_id}.json")


def load_progress(shard_id: int) -> List[Dict]:
    prev_file = get_shard_path(shard_id)
    if not os.path.exists(prev_file):
        return []
    with open(prev_file, "r", encoding="utf-8") as f:
        prev = json.load(f)
    return prev if prev else []


def save_progress(results: List[Dict], shard_id: int):
    results = sorted(results, key=lambda x: x["shard_index"])

    os.makedirs(PROCESSED_NUMINA_SHARDS_PATH, exist_ok=True)
    out_file = get_shard_path(shard_id)

    fd, temp_path = tempfile.mkstemp(
        dir=PROCESSED_NUMINA_SHARDS_PATH,
        prefix=f"shard_{shard_id}_",
        suffix=".tmp",
    )

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            json.dump(results, tmp_file, indent=2, ensure_ascii=False)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        os.replace(temp_path, out_file)

    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise


def remove_lean_comments(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"/-(?:.|\n)*?-/", "", text)
    text = re.sub(r"(?m)^\s*--.*$", "", text)
    lines = [line.rstrip() for line in text.split("\n") if line.strip() != ""]
    return "\n".join(lines)


def normalize_statement(statement: str) -> str:
    statement = statement.replace("\r\n", "\n").replace("\r", "\n").strip()
    if ":= by" not in statement:
        raise ValueError("formal_statement must contain ':= by'")
    return statement


def extract_proof_from_ground_truth(formal_ground_truth: str) -> str:
    text = formal_ground_truth.replace("\r\n", "\n").replace("\r", "\n")
    theorem_match = re.search(r"(?m)^(theorem|lemma|example)\b", text)
    if theorem_match is None:
        raise ValueError("Cannot find theorem/lemma/example in formal_ground_truth")

    header_and_after = text[theorem_match.start():]
    by_match = re.search(r":=\s*by\b", header_and_after)
    if by_match is None:
        raise ValueError("Cannot find ':= by' in formal_ground_truth")

    proof_raw = header_and_after[by_match.end():].lstrip("\n")
    return remove_lean_comments(proof_raw)


def get_proof_text(example: Dict) -> str:
    formal_ground_truth = (example.get("formal_ground_truth") or "").strip()
    if formal_ground_truth:
        return extract_proof_from_ground_truth(formal_ground_truth)

    formal_proof = (example.get("formal_proof") or "").strip()
    if formal_proof:
        return extract_proof_from_ground_truth(formal_proof)

    raise ValueError("No usable proof found in formal_ground_truth or formal_proof")


def seg_proof(proof: str) -> List[str]:
    proof_lines = [line.rstrip() for line in proof.splitlines() if line.strip() != ""]

    def count_indent(line):
        return len(line) - len(line.lstrip(" "))

    indents = [count_indent(line) for line in proof_lines]
    min_indent = min(indents) if indents else 0
    proof_lines = [line[min_indent:] for line in proof_lines]

    if not proof_lines or proof_lines[0].startswith(" "):
        return []

    def merge_lines_by_prefix(lines, prefix):
        result = []
        current_block = []

        for line in lines:
            if not line.startswith(prefix):
                if current_block:
                    result.append("\n".join(current_block))
                current_block = [line]
            else:
                if not current_block:
                    return []
                current_block.append(line)

        if current_block:
            result.append("\n".join(current_block))

        return result

    proof_steps = merge_lines_by_prefix(proof_lines, " ")
    proof_steps = merge_lines_by_prefix(proof_steps, "<;>")
    proof_steps = merge_lines_by_prefix(proof_steps, "}")
    proof_steps = merge_lines_by_prefix(proof_steps, ")")

    def merge_lines_by_suffix(lines, suffix):
        result = []
        current_block = []

        for line in lines:
            if line.endswith(suffix):
                if current_block:
                    current_block.append(line)
                else:
                    current_block = [line]
            else:
                if current_block:
                    current_block.append(line)
                    result.append("\n".join(current_block))
                    current_block = []
                else:
                    result.append(line)

        if current_block:
            result.append("\n".join(current_block))

        return result

    proof_steps = merge_lines_by_suffix(proof_steps, "<;>")
    proof_steps = merge_lines_by_suffix(proof_steps, "{")
    proof_steps = merge_lines_by_suffix(proof_steps, "(")

    return proof_steps


def extract_proof_path(shard_id: int, repl_code: str, proof_steps: List[str]) -> List[Dict]:
    if not proof_steps:
        return []

    dojo_ctx = None
    try:
        dojo_ctx = Dojo(
            root_dir=Path(LEAN4_REPO_PATH),
            entry=repl_code,
            timeout=300,
            DOJO_NUM_THREADS=1,
            DOJO_MEMORY_LIMIT=32,
            tempfile_prefix=f"numina_{shard_id}_",
        )
        dojo = dojo_ctx.__enter__()

        proof_path = []

        cur_state = dojo.init_state
        if not isinstance(cur_state, TacticState):
            return []

        for step in proof_steps:
            proof_path.append({
                "state": cur_state.pp,
                "tactic": step,
            })

            cur_state = dojo.run_tac(cur_state, step)
            if not isinstance(cur_state, NormalResult):
                return []

            if isinstance(cur_state, ProofFinished):
                break

        if not isinstance(cur_state, ProofFinished):
            return []

        proof_path.append({
            "state": "ProofFinished",
            "tactic": None,
        })

    except Exception:
        return []

    finally:
        if dojo_ctx is not None:
            try:
                dojo_ctx.__exit__(None, None, None)
            except Exception:
                pass

    return proof_path


def build_repl_code(statement: str) -> str:
    return "import Lean4Repl\n" + statement + "\n  lean_dojo_repl\n  sorry"


def load_numina_dataset() -> Dataset:
    return load_from_disk(RAW_NUMINA_PATH)["train"]


def worker(
    ds: Dataset,
    shard_id: int,
    save_step: int,
    show_progress: bool,
    load_prev: bool,
) -> None:
    results = []
    solved_indices = set()

    if load_prev:
        prev = load_progress(shard_id=shard_id)
        solved_indices = {res["shard_index"] for res in prev}
        results.extend(prev)

    if show_progress:
        ds = tqdm(
            iterable=ds,
            desc=f"Processing shard {shard_id} (0-based index, total {NUM_SHARDS})",
            position=int(shard_id / SHOW_PROGRESS_INTERVAL),
        )

    for i, example in enumerate(ds):
        base_result = {
            "uuid": example.get("uuid", ""),
            "shard_id": shard_id,
            "shard_index": i,
        }

        try:
            if load_prev and i in solved_indices:
                continue

            statement = normalize_statement(example["formal_statement"])
            proof = get_proof_text(example)
            proof_steps = seg_proof(proof)
            repl_code = build_repl_code(statement)

            proof_path = extract_proof_path(shard_id, repl_code, proof_steps)
            if not proof_path:
                raise ValueError("Skipping this example")

            result = dict(base_result)
            result["proof_path"] = proof_path
            results.append(result)

        except Exception:
            result = dict(base_result)
            result["proof_path"] = []
            results.append(result)

        if (i + 1) % save_step == 0:
            save_progress(results, shard_id)

    save_progress(results, shard_id)


def main():
    argparser = argparse.ArgumentParser()
    argparser.add_argument(
        "--workers",
        type=int,
        required=True,
        help="Number of parallel worker processes",
    )
    argparser.add_argument(
        "--start_shard",
        type=int,
        default=0,
        help="Starting shard index (inclusive)",
    )
    argparser.add_argument(
        "--save_step",
        type=int,
        default=100,
        help="Interval for saving progress",
    )
    argparser.add_argument(
        "--load_prev",
        action="store_true",
        default=False,
        help="Whether to load previous results before processing",
    )
    args = argparser.parse_args()

    ds = load_numina_dataset().filter(
        lambda x: x["ground_truth_type"] in {"complete", "traced"} or (x["ground_truth_type"] is None and x.get("formal_proof") and x["formal_proof"].strip())
    )

    if args.workers > cpu_count() or args.workers > NUM_SHARDS:
        args.workers = min(cpu_count(), NUM_SHARDS)

    processes: List[Tuple[int, Process]] = []

    try:
        for i in range(args.start_shard, min(NUM_SHARDS, args.start_shard + args.workers)):
            p = Process(
                target=worker,
                kwargs=dict(
                    ds=ds.shard(
                        num_shards=NUM_SHARDS,
                        index=i,
                        contiguous=True,
                    ),
                    shard_id=i,
                    save_step=args.save_step,
                    show_progress=(i % SHOW_PROGRESS_INTERVAL == 0),
                    load_prev=args.load_prev,
                ),
            )
            p.start()
            processes.append((i, p))

        for i, p in processes:
            p.join()
            if p.exitcode != 0:
                print(f"Worker {i} exited with error (exitcode={p.exitcode})")

    except KeyboardInterrupt:
        print("\nCtrl+C detected. Terminating all child processes...")
        for _, p in processes:
            if p.is_alive():
                p.terminate()
        for _, p in processes:
            p.join()
        print("All processes terminated. Exiting.")


if __name__ == "__main__":
    if DEBUG:
        worker(
            ds=load_numina_dataset().filter(
                lambda x: x["ground_truth_type"] in {"complete", "traced"} or (x["ground_truth_type"] is None and x.get("formal_proof") and x["formal_proof"].strip())
            ).shard(
                num_shards=NUM_SHARDS,
                index=0,
                contiguous=True,
            ),
            shard_id=0,
            save_step=50,
            show_progress=True,
            load_prev=True,
        )
    else:
        main()
