import os
os.environ['RAY_DEDUP_LOGS'] = '0'
import time
import math
import torch
import asyncio
import ray
import json
from tqdm import tqdm
from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Union, Tuple, Any
from ray.util.queue import Queue, Empty
from dojo import (
    Dojo,
    DojoCrashError,
    TracedTheorem,
    TacticState,
    LeanError,
    ProofFinished,
    ProofGivenUp,
    TacticResult,
)
from eval.tree import (
    UnsolvedNode,
    InvalidNode,
    SolvedNode,
    Status,
    set_node_attrs,
    get_proof,
    get_tree_info,
    visualize_search_tree,
)
from eval.client import GeneratorClient
from eval.utils import (
    Color,
    get_client_url,
    get_minif2f_test_theorem_difficulty,
)
from eval.config import load_model_config
from transformers import AutoTokenizer

class Prover(ABC):
    def __init__(
        self,
        repo_path: str,
        prover_id: int,
        leandojo_kwargs: Dict,
        result_dir: str,
    ):
        self.repo_path = repo_path
        self.prover_id = prover_id
        self.leandojo_tactic_timeout = leandojo_kwargs.get("leandojo_tactic_timeout", 30)
        self.leandojo_num_threads = leandojo_kwargs.get("leandojo_num_threads", 1)
        self.leandojo_memory_limit = leandojo_kwargs.get("leandojo_memory_limit_gb", 32)
        self.result_dir = result_dir

        self.model_config = load_model_config()
        model_path = self.model_config["model_path"]
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        url = get_client_url(self.model_config['host'], self.model_config['port'])
        os.environ.pop('http_proxy', None)
        os.environ.pop('https_proxy', None)
        self.client = GeneratorClient(url)

    async def search(
        self,
        thm: Union[TracedTheorem, Tuple[str, str]],
        task_start_time: Optional[float] = None,
    ) -> None: # Tuple[str, str] is (theorem_name, theorem_code)
        self._clear_runtime()
        self.task_start_time = task_start_time
        
        self.thm = thm

        self.dojo = Dojo(
            self.repo_path, 
            self.thm, 
            self.leandojo_tactic_timeout,
            self.leandojo_num_threads,
            self.leandojo_memory_limit
        )
        await asyncio.to_thread(self.dojo.spawn_lean_pexpect)
        init_state = self.dojo.init_state
        
        self.root = UnsolvedNode(
            leandojo_state=init_state,
            is_terminal=True,
            cum_logprob=0.0, 
            depth=0,
        )
        
        self.lean_nodes = self.dojo.id2tr
        self.tree_nodes[0] = self.root
        self.sampling_cnt = 0
        self.sampling_size = 0
        self.tactic_cnt = 0
        self.tactic_token = 0
        self.tactic_dedup_cnt = 0
        self.tactic_dedup_token = 0

        await self.client._test_connection()
        await self._search()
    
    @abstractmethod
    async def _search(self) -> None:
        raise NotImplementedError

    def _build_prompt(
        self,
        state: str,
    ) -> str:
        return f"[GOAL]\n{state}\n[PROOFSTEP]\n"
        # return f"{state}:::"

    def _normalize_logprobs(
        self,
        suggestions: List[Tuple[str, float]]
    ) -> List[Tuple[str, float, float]]:
        if not suggestions:
            return []

        # Extract logprobs
        logprobs = [logprob for _, logprob in suggestions]

        # Numerical stability: subtract max logprob before exponentiation
        max_logprob = max(logprobs)
        exps = [math.exp(s - max_logprob) for s in logprobs]
        total = sum(exps)

        return [
            (tactic, logprob, exp_logprob / total)
            for (tactic, logprob), exp_logprob in zip(suggestions, exps)
        ]

    def _filter_duplicate_suggestions(
        self,
        suggestions: List[Tuple[str, float]],
        normalize: bool = True, 
    ) -> List[Union[Tuple[str, float, float], Tuple[str, float]]]: # return (tactic, logprob, normalized_logprob) if normalize else (tactic, logprob)
        filtered_suggestions = {}
        for tactic, logprob in suggestions:
            tactic = tactic.strip()
            if tactic not in filtered_suggestions or logprob > filtered_suggestions[tactic]:
                filtered_suggestions[tactic] = logprob
        suggestions = [(tactic, logprob) for tactic, logprob in filtered_suggestions.items()]
        if normalize:
            suggestions = self._normalize_logprobs(suggestions)
        suggestions = sorted(suggestions, key=lambda x: x[1], reverse=True)
        self.tactic_dedup_cnt += len(suggestions)
        self.tactic_dedup_token += sum(len(self.tokenizer.encode(x[0], add_special_tokens=False)) for x in suggestions)
        return suggestions
        
    @torch.no_grad()
    async def _generate_tactics(
        self, 
        leandojo_state: TacticState, 
        focus_first_goal: bool = True,
        mode: str = "sampling", 
        normalize: bool = True,
        kwargs: Optional[Dict] = None
    ) -> List[Union[Tuple[str, float], Tuple[str, float, float]]]:
        start_time = time.time()
        try:
            suggestions = await self.client.async_generate_tactics(
                prompt=self._build_prompt(leandojo_state.pp1 if focus_first_goal else leandojo_state.pp),
                mode=mode,
                kwargs=kwargs
            )
            self.sampling_cnt += 1
            self.sampling_size += kwargs['n']
        except (asyncio.TimeoutError, asyncio.CancelledError):
            self.model_elapsed_time += time.time() - start_time
            raise
        self.model_elapsed_time += time.time() - start_time
        suggestions = [(item['tactic'], item['logprob']) for item in suggestions['suggestions']]
        self.tactic_cnt += len(suggestions)
        self.tactic_token += sum(len(self.tokenizer.encode(tactic, add_special_tokens=False)) for tactic, _ in suggestions)
        return self._filter_duplicate_suggestions(suggestions, normalize=normalize)

    @torch.no_grad()
    async def _generate_tactics_for_multi_settings(
        self, 
        leandojo_state: TacticState, 
        settings: List[Dict],
    ) -> List[Tuple[str, float]]:
        start_time = time.time()
        suggestions = []

        for setting in settings:
            mode = setting.get("mode", "sampling")
            focus_first_goal = setting.get("focus_first_goal", True)
            kwargs = setting.get("kwargs", None)
            try:
                setting_suggestions = await self._generate_tactics(
                    leandojo_state=leandojo_state,
                    focus_first_goal=focus_first_goal,
                    mode=mode,
                    normalize=False,
                    kwargs=kwargs,
                )
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self.model_elapsed_time += time.time() - start_time
                raise
            suggestions.extend(setting_suggestions)
        
        self.model_elapsed_time += time.time() - start_time

        suggestions = self._filter_duplicate_suggestions(suggestions, normalize=True)
        
        return suggestions

    async def _run_tactic(
        self, 
        leandojo_state: TacticState,
        tactic: str, 
        restore_on_failure: bool = True,
    ) -> TacticResult:
        start_time = time.time()

        try:
            leandojo_new_state = await asyncio.to_thread(
                self.dojo.run_tac, leandojo_state, tactic, restore_on_failure
            )
        except (asyncio.TimeoutError, asyncio.CancelledError, DojoCrashError):
            self.dojo_elapsed_time += time.time() - start_time
            raise
        
        self.dojo_elapsed_time += time.time() - start_time

        return leandojo_new_state

    def get_result(self) -> Dict[str, Any]:
        if isinstance(self.thm, TracedTheorem):
            theorem_repo_path = str(self.thm.root_dir)
            theorem_file_path = str(self.thm.path)
            theorem_name = self.thm.name
        else:
            theorem_repo_path = None
            theorem_file_path = None
            theorem_name = self.thm[0] if self.thm else None

        try:
            if self.root:
                set_node_attrs(self.root)

            tree_nodes = list(self.tree_nodes.values())
            lean_nodes = list(self.lean_nodes.values())

            num_unsolved_nodes = 0
            num_invalid_nodes = 0
            num_solved_nodes = 0
            for node in tree_nodes:
                if isinstance(node, UnsolvedNode):
                    num_unsolved_nodes += 1
                elif isinstance(node, InvalidNode):
                    num_invalid_nodes += 1
                elif isinstance(node, SolvedNode):
                    num_solved_nodes += 1

            num_leanerror_nodes = 0
            num_prooffinished_nodes = 0
            num_proofgivenup_nodes = 0
            num_tacticstate_nodes = 0
            for node in lean_nodes:
                if isinstance(node, LeanError):
                    num_leanerror_nodes += 1
                elif isinstance(node, ProofFinished):
                    num_prooffinished_nodes += 1
                elif isinstance(node, ProofGivenUp):
                    num_proofgivenup_nodes += 1
                elif isinstance(node, TacticState):
                    num_tacticstate_nodes += 1

            return {
                "theorem": {
                    "repo_path": theorem_repo_path,
                    "file_path": theorem_file_path,
                    "name": theorem_name,
                },
                "sampling": {
                    "num_calls": self.sampling_cnt,
                    "num_samples": self.sampling_size,
                    "num_tactics": self.tactic_cnt,
                    "num_tactic_tokens": self.tactic_token,
                    "num_dedup_tactics": self.tactic_dedup_cnt,
                    "num_dedup_tactic_tokens": self.tactic_dedup_token,
                    "num_advanced_tactics": getattr(self, "advanced_tactic_cnt", 0),
                    "num_advanced_tactic_tokens": getattr(self, "advanced_tactic_token", 0),
                    "num_fully_executed_tactics": getattr(self, "fully_executed_tactic_cnt", 0),
                    "num_fully_executed_tactic_tokens": getattr(self, "fully_executed_tactic_token", 0),
                },
                "status": self.root.status.name if (self.root and self.root.status) else Status.UNSOLVED.name,
                "proof": get_proof(self.root) if self.root else None,
                "elapsed_times": {
                    "dojo_elapsed_time": self.dojo_elapsed_time,
                    "model_elapsed_time": self.model_elapsed_time,
                    "total_elapsed_time": self.total_elapsed_time,
                    "finished_elapsed_time": time.time() - self.task_start_time if self.task_start_time is not None else None,
                },
                "tree_nodes": {
                    "num_tree_nodes": len(tree_nodes),
                    "num_unsolved_nodes": num_unsolved_nodes,
                    "num_invalid_nodes": num_invalid_nodes,
                    "num_solved_nodes": num_solved_nodes,
                },
                "lean_nodes": {
                    "num_lean_nodes": len(lean_nodes),
                    "num_leanerror_nodes": num_leanerror_nodes,
                    "num_prooffinished_nodes": num_prooffinished_nodes,
                    "num_proofgivenup_nodes": num_proofgivenup_nodes,
                    "num_tacticstate_nodes": num_tacticstate_nodes,
                },
                "num_expansions": self.num_expansions,
            }

        except Exception as e:
            print(f"🚨[Prover {self.prover_id}] get_result failed: {repr(e)}")
            return {
                "theorem": {
                    "repo_path": theorem_repo_path,
                    "file_path": theorem_file_path,
                    "name": theorem_name,
                },
                "status": Status.UNSOLVED.name,
                "proof": None,
                "elapsed_times": {
                    "dojo_elapsed_time": self.dojo_elapsed_time,
                    "model_elapsed_time": self.model_elapsed_time,
                    "total_elapsed_time": self.total_elapsed_time,
                },
                "tree_nodes": {},
                "lean_nodes": {},
                "num_expansions": self.num_expansions,
            }

    def _clear_runtime(self) -> None:
        self.thm = None
        self.dojo = None
        self.root = None
        self.task_start_time = None

        self.tree_nodes = {}
        self.lean_nodes = {}

        self.dojo_elapsed_time = 0.0
        self.model_elapsed_time = 0.0
        self.total_elapsed_time = 0

        self.num_expansions = 0

    def debug(self, msg: str) -> None:
        if not os.path.exists("/data0/zjk/ATP/DoBeVi/log/"):
            os.makedirs("/data0/zjk/ATP/DoBeVi/log/")
        with open(f"/data0/zjk/ATP/DoBeVi/log/{self.prover_id}_debug.log", "a") as f:
            f.write(msg + "\n")

@ray.remote
class ProverActor:
    def __init__(
        self, 
        repo_path: str,
        actor_id: int,
        prover_clazz: Prover,
        search_timeout: int,
        search_kwargs: Dict,
        leandojo_kwargs: Dict,
        result_dir: str,
    ):
        self.actor_id = actor_id
        self.prover = prover_clazz(
            repo_path=repo_path,
            prover_id=actor_id,
            leandojo_kwargs=leandojo_kwargs,
            result_dir=result_dir,
            search_kwargs=search_kwargs,
        )
        self.search_timeout = search_timeout

    async def search(
        self,
        input_queue: Queue,
        output_queue: Queue,
        task_start_time: float,
        k: int = 1,
        save_tree: bool = False,
        visualize_tree: bool = False,
    ) -> None:
        while True:
            try:
                thm = input_queue.get_nowait()
            except Empty:
                break

            thm_name = thm.name if isinstance(thm, TracedTheorem) else thm[0]

            for i in range(k):
                try:
                    await asyncio.wait_for(
                        self.prover.search(thm, task_start_time=task_start_time),
                        timeout=self.search_timeout,
                    )
                except asyncio.TimeoutError:
                    print(f"⏰[Actor {self.actor_id}] Theorem '{thm_name}' timed out on try {i+1}/{k}.")
                except Exception as e:
                    print(f"🚨[Actor {self.actor_id}] Theorem '{thm_name}' encountered an error on try {i+1}/{k}: {repr(e)}")

                result = self.prover.get_result()

                if result['status'] == Status.SOLVED.name:
                    result['try'] = i + 1
                    break

                if 'try' not in result:
                    result['try'] = k

            if save_tree and self.prover.root:
                tree_data = get_tree_info(
                    root=self.prover.root,
                    repo_path=result['theorem']['repo_path'],
                    file_path=result['theorem']['file_path'],
                    theorem_name=result['theorem']['name'],
                )
                os.makedirs(os.path.join(self.prover.result_dir, "tree"), exist_ok=True)
                tree_file_path = os.path.join(
                    self.prover.result_dir,
                    f"tree/{result['theorem']['name'].replace('/', '_')}_tree.json"
                )
                with open(tree_file_path, 'w') as f:
                    json.dump(tree_data, f, indent=4)
                # print(f"🌲[Actor {self.actor_id}] Saved search tree for theorem '{thm_name}' to {tree_file_path}")
            
            if visualize_tree and self.prover.root:
                os.makedirs(os.path.join(self.prover.result_dir, "visualize"), exist_ok=True)
                visualize_search_tree(
                    root=self.prover.root,
                    visual_dir=os.path.join(self.prover.result_dir, "visualize"),
                    thm_name=result['theorem']['name'],
                    actor_id=self.actor_id,
                )
                # print(f"🎨[Actor {self.actor_id}] Visualized search tree for theorem '{thm_name}'")

            output_queue.put_nowait(result)

class ProverScheduler:
    def __init__(
        self, 
        repo_path: str,
        num_provers: int,
        prover_clazz: Prover,
        search_timeout: int,
        search_kwargs: Dict,
        leandojo_kwargs: Dict,
        result_dir: str,
        ray_temp_dir: str,
    ):
        self.num_provers = num_provers
        ray.init(
            _temp_dir=ray_temp_dir, 
            ignore_reinit_error=True
        )

        self.prover_actors = [
            ProverActor.remote(
                repo_path=repo_path,
                actor_id=i,
                prover_clazz=prover_clazz,
                search_timeout=search_timeout,
                leandojo_kwargs=leandojo_kwargs,
                search_kwargs=search_kwargs,
                result_dir=result_dir,
            )
            for i in range(num_provers)
        ]
    
    def search(
        self,
        theorems: List[Union[TracedTheorem, Tuple[str, str]]],
        k: int = 1,
        save_tree: bool = False,
        visualize_tree: bool = False,
    ) -> List[Dict]:
        if os.path.exists("/data0/xs/LLM-ATP/dataset/miniF2F-lean4/MiniF2F/temp_files"):
            os.system("rm -rf /data0/xs/LLM-ATP/dataset/miniF2F-lean4/MiniF2F/temp_files/*")
            print("🧹 Cleared temporary files in /data0/xs/LLM-ATP/dataset/miniF2F-lean4/MiniF2F/temp_files/")

        # if os.path.exists("/home/xs/atp/FineLeanCorpus-lean/FineLeanCorpusLean/temp_files"):
        #     os.system("rm -rf /home/xs/atp/FineLeanCorpus-lean/FineLeanCorpusLean/temp_files/*")
        #     print("🧹 Cleared temporary files in /home/xs/atp/miniF2F-lean4/MiniF2F/miniF2F-lean4/temp_files/")

        results = []
        input_queue = Queue()
        output_queue = Queue()

        for thm in theorems:
            input_queue.put(thm)
        
        task_start_time = time.time()
        
        # start prover actors
        tasks = [
            self.prover_actors[i].search.remote(input_queue, output_queue, task_start_time, k, save_tree, visualize_tree) 
            for i in range(self.num_provers)
        ]

        # monitor the progress
        self.success_num = 0
        self.failed_num = 0
        self.total_num = len(theorems)

        pbar = tqdm(total=self.total_num)
        def monitor():
            total_sample_cnt = 0
            total_sample_size = 0
            while len(results) < self.total_num:
                result = output_queue.get()
                total_sample_cnt += result['sampling']['num_calls']
                total_sample_size += result['sampling']['num_samples']
                
                theorem_name = result['theorem']['name']

                if result['status'] == Status.SOLVED.name:
                    self.success_num += 1
                else:
                    self.failed_num += 1
                
                results.append(result)
                pbar.update(1)

                stats_line = (
                    f"✅ Solved: {self.success_num}{Color.END} | "
                    f"❌ Failed: {self.failed_num}{Color.END} | "
                    f"📜 Total: {len(results)}/{self.total_num}{Color.END}"
                )                
                print(stats_line)

                print(
                    f"{Color.GREEN if result['status'] == Status.SOLVED.name else Color.RED}"
                    f"Latest Theorem: {theorem_name}\n"
                    f"Status        : {result['status']}\n"
                    f"{Color.END}\n"
                )

                print(
                    f"🧪 Total Sampling Calls: {total_sample_cnt}\n"
                    f"📦 Total Samples Generated: {total_sample_size}\n"
                )

                # difficulty = get_minif2f_test_theorem_difficulty(theorem_name)
                # print(
                #     f"{Color.GREEN if result['status'] == Status.SOLVED.name else (Color.YELLOW if difficulty != 'easy' else Color.RED)}"
                #     f"Latest Theorem: {theorem_name}\n"
                #     f"Status        : {result['status']}\n"
                #     f"Difficulty    : {difficulty}\n"
                #     f"{Color.END}\n"
                # )

            pbar.close()
        
        monitor()
        # stop prover actors
        ray.get(tasks)
        ray.shutdown()
        
        return results
