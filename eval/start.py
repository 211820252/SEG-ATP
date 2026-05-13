import argparse
import json
import os
import signal
import subprocess
import sys
import time
import yaml
from pathlib import Path
from typing import Optional


class Color:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    CYAN = "\033[36m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    RED = "\033[31m"
    MAGENTA = "\033[35m"


def color(text: str, c: str) -> str:
    return f"{c}{text}{Color.RESET}"


def print_server_config(task_name: str, server_cfg: dict):
    print(color(f"\n===== TASK [{task_name}] - SERVER CONFIG =====", Color.MAGENTA))
    for k in [
        "devices",
        "model_type",
        "model_path",
        "value_network_path",
        "host",
        "port",
        "log_level",
        "enable_async",
        "ray_temp_dir",
    ]:
        if k in server_cfg:
            print(color(f"{k}: {server_cfg[k]}", Color.MAGENTA))


def build_server_cmd(server_cfg: dict):
    cmd = [
        "python",
        "-m",
        "model",
        "--devices",
        str(server_cfg["devices"]),
        "--model_type",
        str(server_cfg["model_type"]),
        "--model_path",
        str(server_cfg["model_path"]),
        "--value_network_path",
        str(server_cfg.get("value_network_path", "")),
        "--host",
        str(server_cfg.get("host", "0.0.0.0")),
        "--port",
        str(server_cfg.get("port", 8000)),
        "--log_level",
        str(server_cfg.get("log_level", "info")),
        "--ray_temp_dir",
        str(server_cfg["ray_temp_dir"]),
    ]

    if server_cfg.get("enable_async", False):
        cmd.append("--enable_async")

    return cmd


def launch_server(server_cfg: dict, cwd: Optional[Path] = None, server_startup_delay = 60) -> subprocess.Popen:
    print_server_config(server_cfg.get("name", "UNKNOWN"), server_cfg)

    cmd = build_server_cmd(server_cfg)
    cmd_str = " ".join(map(str, cmd))

    print(color(f"\n[SERVER CMD]\n{cmd_str}", Color.CYAN))
    print(color("\n[SERVER] Starting...", Color.GREEN))

    proc = subprocess.Popen(cmd, cwd=str(cwd) if cwd else None)

    time.sleep(server_startup_delay)

    if proc.poll() is not None:
        print(color("[SERVER] ERROR: server process exited early!", Color.RED))
        sys.exit(1)

    print(color(f"[SERVER] Started with PID {proc.pid}", Color.GREEN))
    return proc


def stop_server(proc: subprocess.Popen, timeout: int = 10):
    if proc.poll() is not None:
        print(color(f"[SERVER] Already exited (code={proc.returncode})", Color.YELLOW))
        return

    print(color("\n[SERVER] Stopping (SIGTERM)...", Color.YELLOW))
    try:
        proc.terminate() 
    except Exception as e:
        print(color(f"[SERVER] terminate() failed: {e}", Color.RED))

    try:
        proc.wait(timeout=timeout)
        print(color(f"[SERVER] Stopped with code={proc.returncode}", Color.GREEN))
    except subprocess.TimeoutExpired:
        print(color("[SERVER] Still alive, sending SIGKILL...", Color.RED))
        try:
            proc.kill()
        except Exception as e:
            print(color(f"[SERVER] kill() failed: {e}", Color.RED))


def print_eval_config(task_name: str, eval_name: str, eval_cfg: dict):
    print(color(f"\n===== TASK [{task_name}] - EVAL [{eval_name}] CONFIG =====", Color.MAGENTA))
    keys_to_show = [
        "cnt",
        "lean_repo_path",
        "lean_file_paths",
        "lean_code_json_paths",
        "pass_k",
        "num_provers_per_gpu",
        "algorithm",
        "search_timeout",
        "search_kwargs",
        "leandojo_kwargs",
        "output_dir",
        "ray_temp_dir",
        "save_tree",
        "visualize_tree",
    ]
    for k in keys_to_show:
        if k in eval_cfg:
            v = eval_cfg[k]

            if isinstance(v, dict):
                v = json.dumps(v, indent=2, ensure_ascii=False)
            
            print(color(f"{k}: {v}", Color.MAGENTA))


def build_eval_cmd(eval_cfg: dict):
    cmd = [
        "python",
        "-m",
        "eval",
        "--lean_repo_path",
        str(eval_cfg["lean_repo_path"]),
        "--lean_file_paths",
        " ".join(eval_cfg.get("lean_file_paths", [])),
        "--lean_code_json_paths",
        " ".join(eval_cfg.get("lean_code_json_paths", [])),
        "--pass_k",
        str(eval_cfg["pass_k"]),
        "--num_provers_per_gpu",
        str(eval_cfg["num_provers_per_gpu"]),
        "--algorithm",
        str(eval_cfg["algorithm"]),
        "--search_timeout",
        str(eval_cfg["search_timeout"]),
        "--search_kwargs",
        json.dumps(eval_cfg.get("search_kwargs", {}), ensure_ascii=False),
        "--leandojo_kwargs",
        json.dumps(eval_cfg.get("leandojo_kwargs", {}), ensure_ascii=False),
        "--output_dir",
        str(eval_cfg["output_dir"]),
        "--ray_temp_dir",
        str(eval_cfg["ray_temp_dir"]),
    ]

    if eval_cfg.get("save_tree", False):
        cmd.append("--save_tree")
    if eval_cfg.get("visualize_tree", False):
        cmd.append("--visualize_tree")

    return cmd


def run_eval(eval_cfg: dict, task_name: str, cwd: Path | None = None):
    eval_name = eval_cfg.get("name", "UNKNOWN")
    print_eval_config(task_name, eval_name, eval_cfg)

    cnt = int(eval_cfg.get("cnt", 1))
    for i in range(1, cnt + 1):
        print(color(f"\n[EVAL {eval_name}] Run {i}/{cnt}", Color.CYAN))
        cmd = build_eval_cmd(eval_cfg)
        cmd_str = " ".join(map(str, cmd))
        print(color(f"[EVAL CMD]\n{cmd_str}", Color.CYAN))

        try:
            subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)
            print(color(f"[EVAL {eval_name}] Run {i}/{cnt} finished.", Color.GREEN))
        except subprocess.CalledProcessError as e:
            print(color(f"[EVAL {eval_name}] Run {i}/{cnt} FAILED (code={e.returncode})", Color.RED))
            raise


def load_tasks(config_path: Path) -> list[dict]:
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    tasks = data.get("tasks", [])
    if not isinstance(tasks, list):
        raise ValueError("YAML 顶层 'tasks' 必须是列表")
    return tasks


def main():
    current_dir = str(Path(__file__).resolve().parent)

    parser = argparse.ArgumentParser(description="Run tasks from YAML config.")
    parser.add_argument(
        "--config",
        action="store",
        type=str,
        default=f"{current_dir}/tasks.yaml",
        help="Path to YAML config file (default: tasks.yaml)",
    )
    parser.add_argument(
        "--cwd",
        action="store",
        type=str,
        default=f"{current_dir}/src",
        help="Working directory to run python commands (default: src/)",
    )
    args = parser.parse_args()

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.is_file():
        print(color(f"Config file not found: {config_path}", Color.RED))
        sys.exit(1)

    cwd = Path(args.cwd).expanduser().resolve()

    tasks = load_tasks(config_path)
    print(color(f"Loaded {len(tasks)} task(s) from {config_path}", Color.GREEN))

    for task_idx, task in enumerate(tasks, start=1):
        task_name = task.get("name", f"task_{task_idx}")
        print(color(f"\n\n==================== RUN TASK [{task_name}] ({task_idx}/{len(tasks)}) ====================", Color.BOLD))

        server_cfg = task.get("server")
        if not server_cfg:
            print(color(f"[TASK {task_name}] No server config, skip.", Color.YELLOW))
            continue

        server_cfg = dict(server_cfg)
        server_cfg.setdefault("name", task_name)

        server_proc = None
        try:
            server_proc = launch_server(server_cfg, cwd=cwd)

            eval_tasks = task.get("eval", [])
            if not isinstance(eval_tasks, list):
                raise ValueError(f"[TASK {task_name}] 'eval' must be a list")

            for eval_idx, eval_cfg in enumerate(eval_tasks, start=1):
                eval_name = eval_cfg.get("name", f"eval_{eval_idx}")
                print(color(f"\n--- TASK [{task_name}] / EVAL [{eval_name}] ({eval_idx}/{len(eval_tasks)}) ---", Color.BOLD))
                run_eval(eval_cfg, task_name=task_name, cwd=cwd)

        except KeyboardInterrupt:
            print(color("\n[MAIN] KeyboardInterrupt received, stopping server...", Color.YELLOW))
            if server_proc is not None:
                stop_server(server_proc)
            sys.exit(1)
        except Exception as e:
            print(color(f"[MAIN] Exception: {e}", Color.RED))
            if server_proc is not None:
                stop_server(server_proc)
            sys.exit(1)

        if server_proc is not None:
            stop_server(server_proc)

    print(color("\nAll tasks finished.", Color.GREEN))

if __name__ == "__main__":
    main()
