import os
import logging
from typing import Optional, List, Tuple, Union
import json
from pathlib import Path
import datetime
from datetime import timedelta
import time

from dojo import (
    TracedRepo,
    TracedTheorem,
)
from eval.tree import Status
from eval.prover import ProverScheduler
from tqdm import tqdm

from eval.utils import get_prover_clazz
from eval.config import get_eval_config, load_model_config

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['RAY_DEDUP_LOGS'] = '0' 
os.environ['RAY_memory_monitor_refresh_ms'] = '0'
os.environ["VLLM_CONFIGURE_LOGGING"] = '0'

def collect_lean_files(repo_path: str, input_paths: List[str]) -> List[str]:
    repo = Path(repo_path).resolve()
    input_paths = [p for p in input_paths if p.strip() != '']
    result = set()

    for raw_path in input_paths:
        path = Path(raw_path)
        full_path = path.resolve() if path.is_absolute() else (repo / path).resolve()

        # ❗ Warn if path does not exist
        if not full_path.exists():
            logging.error(f"Path does not exist and was skipped: {raw_path}")
            continue

        # ❗ Warn if path is outside the repo
        try:
            full_path.relative_to(repo)
        except ValueError:
            logging.error(f"Path is outside the repository and was skipped: {raw_path}")
            continue

        # ✅ Single .lean file
        if full_path.is_file() and full_path.suffix == ".lean":
            rel = full_path.relative_to(repo)
            if ".lake" in rel.parts:
                continue
            result.add(str(rel))

        # ✅ Directory: recursively search for .lean files
        elif full_path.is_dir():
            for file in full_path.rglob("*.lean"):
                try:
                    rel = file.relative_to(repo)
                    if ".lake" in rel.parts:
                        continue
                    result.add(str(rel))
                except ValueError:
                    continue

    return sorted(result)

def collect_json_files(input_paths : List[str]) -> List[str]:
    result = set()

    for raw_path in input_paths:
        path = Path(raw_path)
        full_path = path.resolve() 

        # ❗ Warn if path does not exist
        if not full_path.exists():
            logging.error(f"Path does not exist and was skipped: {raw_path}")
            continue

        # ✅ Single .json file
        if full_path.is_file() and full_path.suffix == ".json":
            result.add(str(full_path))

        # ✅ Directory: recursively search for .json files
        elif full_path.is_dir():
            for file in full_path.rglob("*.json"):
                result.add(str(file.resolve()))

    return sorted(result)

def collect_lean_theorems(
    lean_repo_path: str, 
    lean_file_paths: Optional[List[str]],
    lean_code_json_paths: Optional[List[str]]
) -> List[Union[TracedTheorem, Tuple[str, str]]]:  
    lean_repo = TracedRepo(lean_repo_path)
    theorems = []

    if lean_file_paths:
        lean_files = collect_lean_files(lean_repo_path, lean_file_paths)
        for file_path in tqdm(lean_files, desc="Extracting theorems"):
            theorems_dict = lean_repo.get_traced_theorems_from_file(file_path, True)
            for thm_name, thms in theorems_dict.items():
                theorems.extend(thms)
    
    # if lean_code_json_paths:
    #     json_files = collect_json_files(lean_code_json_paths)
    #     for json_file in tqdm(json_files, desc="Loading theorems from JSON"):
    #         with open(json_file, "r") as f:
    #             data = json.load(f)
    #             for item in data:
    #                 theorem_name = item['theorem_name']
    #                 theorem_code = item['code']
    #                 theorems.append((theorem_name, theorem_code))
        
    return theorems
    
def evaluate(
    model_config: dict,
    eval_config: dict
) -> float:
    repo_path: str = eval_config['lean_repo_path']
    theorems: List[Union[TracedTheorem, Tuple[str, str]]] = collect_lean_theorems( 
        eval_config['lean_repo_path'],
        eval_config['lean_file_paths'],
        eval_config['lean_code_json_paths']
    )
    k: int = eval_config['pass_k']
    num_provers_per_gpu: int = eval_config['num_provers_per_gpu']
    algorithm: str = eval_config['algorithm']
    search_timeout: Optional[int] = eval_config['search_timeout']
    search_kwargs: dict = eval_config['search_kwargs']
    leandojo_kwargs: dict = eval_config['leandojo_kwargs']
    result_dir: str = eval_config['output_dir'] + "/" + f"result_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    ray_temp_dir: Optional[str] = eval_config['ray_temp_dir']

    os.makedirs(result_dir, exist_ok=True)

    scheduler = ProverScheduler(
        repo_path=repo_path,
        num_provers=num_provers_per_gpu * model_config['num_policy_generators'],
        prover_clazz=get_prover_clazz(algorithm),
        search_timeout=search_timeout,
        search_kwargs=search_kwargs,
        leandojo_kwargs=leandojo_kwargs,
        result_dir=result_dir,
        ray_temp_dir=ray_temp_dir,
    )
    
    time_start = time.time()
    results = scheduler.search(
        theorems=theorems,
        k=k,
        save_tree=eval_config['save_tree'],
        visualize_tree=eval_config['visualize_tree'],
    )
    time_end = time.time()
    
    pass_k = scheduler.success_num / scheduler.total_num if scheduler.total_num > 0 else float('nan')

    result_json_path = os.path.join(result_dir, "results.json")
    with open(result_json_path, "w") as f:
        json.dump({
            "pass_k": pass_k,
            "k": k,
            "pass_num": scheduler.success_num,
            "total_num": scheduler.total_num,
            "total_time": time_end - time_start,
            "model_config": model_config,
            "eval_config": eval_config,
            "results": results,
        }, f, indent=4)

    return pass_k

def main() -> None:
    model_config = load_model_config()
    eval_config = get_eval_config()
    pass_k = evaluate(
        model_config=model_config, 
        eval_config=eval_config
    )
    print(f"🔚 Overall Pass@{eval_config['pass_k']}: {pass_k:.4f}")

if __name__ == '__main__':
    main()