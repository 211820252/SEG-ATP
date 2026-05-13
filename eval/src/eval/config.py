import os
import json
import argparse
from pathlib import Path
from model import load_model_config

def get_eval_config():
    # Create ArgumentParser object to handle command-line arguments
    parser = argparse.ArgumentParser(description="Generator configuration")
    
    # Argument for Lean repository path
    parser.add_argument(
        "--lean_repo_path",
        action="store",
        type=str,
        required=True,
        help="Path to the Lean repository"
    )

    # Argument for Lean file/directory paths
    parser.add_argument(
        "--lean_file_paths",
        action="store",
        type=str,
        nargs="+",
        default=[],
        help="List of Lean file/directory paths to evaluate"
    )

    # Argument for Lean code json file/directory paths
    parser.add_argument(
        "--lean_code_json_paths",
        action="store",
        type=str,
        nargs="+",
        default=[],
        help="List of Lean code json file/directory paths to evaluate"
    )

    # Argument for pass@k evaluation parameter
    parser.add_argument(
        "--pass_k",
        action="store",
        type=int,
        default=1,
        help="parameter k for pass@k evaluation"
    )

    # Argument for number of provers per GPU
    parser.add_argument(
        "--num_provers_per_gpu",
        action="store",
        type=int,
        default=8,
        help="Number of provers to run per GPU"
    )

    # Argument for selecting the algorithm
    parser.add_argument(
        "--algorithm",
        action="store",
        type=str,
        choices=[
            "best_first",
            "seg_best_first",
            "internlm_bfs",
            "internlm_goal_rollout_best_first",
            "goal_rollout_best_first",
            "wholeproof",
        ],
        default="best_first",
        help="Name of the algorithm to evaluate"
    )

    # Argument for search timeout in seconds
    parser.add_argument(
        "--search_timeout",
        action="store",
        type=int,
        default=1800,
        help="Timeout for each search in seconds"
    )

    # Argument for additional search keyword arguments in JSON format
    parser.add_argument(
        "--search_kwargs",
        action="store",
        type=json.loads,
        default={ 
            "max_expansions": 600, 
            "beam_size": 8
        },
        help="Additional keyword arguments for the search algorithm in JSON format"
    )

    # Argument for additional LeanDojo keyword arguments in JSON format
    parser.add_argument(
        "--leandojo_kwargs",
        action="store",
        type=json.loads,
        default={
            "leandojo_tactic_timeout": 30,
            "leandojo_num_threads": 1,
            "leandojo_memory_limit_gb": 32,
        },
        help="Additional keyword arguments for LeanDojo in JSON format"
    )

    dobevi_dir = Path(__file__).resolve().parent.parent.parent

    # Argument for output directory
    parser.add_argument(
        "--output_dir",
        action="store",
        type=str,
        default=f"{dobevi_dir}/results",
        help="Directory to store search results"
    )

    # Argument for Ray temporary directory
    parser.add_argument(
        "--ray_temp_dir",
        action="store",
        type=str,
        default=f"{dobevi_dir}/client_ray_cache",
        help="Temporary directory for Ray"
    )

    # Argument for saving the search tree
    parser.add_argument(
        "--save_tree",
        action="store_true",
        help="Whether to save the search tree for each theorem"
    )

    # Argument for visualizing the search tree
    parser.add_argument(
        "--visualize_tree",
        action="store_true",
        help="Whether to visualize the search tree for each theorem"
    )

    # Parse the arguments provided via the command line
    args = parser.parse_args()

    eval_config = vars(args)
    if not os.path.exists(eval_config['output_dir']):
        os.makedirs(eval_config['output_dir'], exist_ok=True)

    return eval_config
