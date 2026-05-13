import asyncio
import heapq
import time
from typing import Dict, List, Optional

from dojo import (
    DojoCrashError,
    LeanError,
    ProofFinished,
    ProofGivenUp,
    TacticState,
)

from eval.algo.best_first_prover import BestFirstProver
from eval.tree import Edge, InvalidNode, Node, SolvedNode, UnsolvedNode


class InternLMBFSProver(BestFirstProver):
    def __init__(
        self,
        repo_path: str,
        prover_id: int,
        leandojo_kwargs: Dict,
        result_dir: str,
        search_kwargs: Dict,
    ):
        super().__init__(repo_path, prover_id, leandojo_kwargs, result_dir, search_kwargs)
        self.internlm_temperature: float = search_kwargs.get("internlm_temperature", 1.1)
        self.internlm_max_tokens: int = search_kwargs.get("internlm_max_tokens", 128)
        self.internlm_stop: List[str] = search_kwargs.get("internlm_stop", ["<|im_end|>"])
        self.internlm_top_k: int = search_kwargs.get("internlm_top_k", -1)
        self.internlm_top_p: float = search_kwargs.get("internlm_top_p", 1.0)
        self.internlm_repetition_penalty: float = search_kwargs.get("internlm_repetition_penalty", 1.0)

    def _get_theorem_name(self) -> str:
        if self.thm is None:
            return ""

        if hasattr(self.thm, "name"):
            return self.thm.name

        if isinstance(self.thm, tuple) and self.thm:
            return self.thm[0]

        return ""

    def _get_proof_before(self, node: UnsolvedNode) -> str:
        tactics: List[str] = []
        current: Optional[Node] = node

        while current is not None and current.in_edge is not None:
            tactics.append(current.in_edge.tactic.strip())
            current = current.in_edge.src

        tactics.reverse()
        return "\n".join(tactic for tactic in tactics if tactic)

    def _build_internlm_prompt(self, node: UnsolvedNode) -> str:
        theorem_name = self._get_theorem_name()
        proof_before = self._get_proof_before(node)
        state_before = node.leandojo_state.pp

        core_prompt = (
            f"---\n"
            f"NAME: {theorem_name}\n\n"
            f"---\n"
            f"PROOF_BEFORE: {proof_before}\n\n"
            f"---\n"
            f"STATE_BEFORE: {state_before}\n\n"
            f"---\n"
            f"TACTIC: "
        )
        return self._wrap_internlm_chat_prompt(core_prompt)

    def _wrap_internlm_chat_prompt(self, prompt: str) -> str:
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

    def _clean_internlm_tactic(self, tactic: str) -> str:
        text = tactic.strip()

        stop_markers = (
            "<|im_end|>",
            "</s>",
            "<|endoftext|>",
            "\n---\nNAME:",
            "\n---\nPROOF_BEFORE:",
            "\n---\nSTATE_BEFORE:",
            "\n---\nTACTIC:",
            "<|im_start|>",
        )
        for marker in stop_markers:
            if marker in text:
                text = text.split(marker, 1)[0].rstrip()

        if text.startswith("TACTIC:"):
            text = text[len("TACTIC:"):].lstrip()

        return text.strip()

    async def _generate_tactics_for_node(
        self,
        node: UnsolvedNode,
        kwargs: Optional[Dict] = None,
    ):
        start_time = time.time()
        prompt = self._build_internlm_prompt(node)
        try:
            suggestions = await self.client.async_generate_tactics(
                prompt=prompt,
                mode="sampling",
                kwargs=kwargs,
            )
            self.sampling_cnt += 1
            self.sampling_size += kwargs["n"]
        except (asyncio.TimeoutError, asyncio.CancelledError):
            self.model_elapsed_time += time.time() - start_time
            raise

        self.model_elapsed_time += time.time() - start_time
        suggestions = [
            (self._clean_internlm_tactic(item["tactic"]), item["logprob"])
            for item in suggestions["suggestions"]
        ]
        suggestions = [(tactic, logprob) for tactic, logprob in suggestions if tactic]
        self.tactic_cnt += len(suggestions)
        self.tactic_token += sum(
            len(self.tokenizer.encode(tactic, add_special_tokens=False)) for tactic, _ in suggestions
        )
        return self._filter_duplicate_suggestions(suggestions, normalize=True)

    async def _search(self):
        start_time = time.time()
        pq = []
        self.vis_cnt: Dict[str, int] = {}

        self.vis_cnt[self.root.leandojo_state.pp] = 1
        heapq.heappush(pq, (self.vis_cnt[self.root.leandojo_state.pp], -self.root.cum_logprob, self.root))

        while pq:
            _, _, node = heapq.heappop(pq)

            try:
                await self._step(node, pq)
            except (asyncio.TimeoutError, asyncio.CancelledError, DojoCrashError):
                self.total_elapsed_time = time.time() - start_time
                raise
            except Exception:
                continue

            if self.max_expansions and self.num_expansions >= self.max_expansions:
                break

        self.total_elapsed_time = time.time() - start_time

    async def _step(self, node: UnsolvedNode, pq: List) -> None:
        assert isinstance(node, UnsolvedNode), "Can only expand unsolved nodes"
        assert isinstance(node.leandojo_state, TacticState), "Search node must have a valid tactic state"

        suggestions = await self._generate_tactics_for_node(
            node=node,
            kwargs={
                "n": self.beam_size,
                "temperature": self.internlm_temperature,
                "max_tokens": self.internlm_max_tokens,
                "stop": self.internlm_stop,
                "top_k": self.internlm_top_k,
                "top_p": self.internlm_top_p,
                "repetition_penalty": self.internlm_repetition_penalty,
            },
        )

        for tactic, logprob, norm_logprob in suggestions:
            leandojo_new_state = await self._run_tactic(node.leandojo_state, tactic)

            if isinstance(leandojo_new_state, ProofFinished):
                new_node = SolvedNode(leandojo_state=leandojo_new_state)
            elif type(leandojo_new_state) in (LeanError, ProofGivenUp):
                new_node = InvalidNode(leandojo_state=leandojo_new_state)
            else:
                assert isinstance(leandojo_new_state, TacticState), (
                    f"Expected TacticState, got {type(leandojo_new_state)}"
                )
                new_node = UnsolvedNode(
                    leandojo_state=leandojo_new_state,
                    cum_logprob=node.cum_logprob + logprob,
                )
                self.vis_cnt[leandojo_new_state.pp] = self.vis_cnt.get(leandojo_new_state.pp, 0) + 1
                heapq.heappush(pq, (self.vis_cnt[leandojo_new_state.pp], -new_node.cum_logprob, new_node))

            self.tree_nodes[leandojo_new_state.id] = new_node
            edge = Edge(
                src=node,
                dst=new_node,
                tactic=tactic,
                logprob=logprob,
                norm_logprob=norm_logprob,
            )
            new_node.in_edge = edge
            node.out_edges.append(edge)

            if isinstance(new_node, SolvedNode):
                pq.clear()
                break

        self.num_expansions += 1
        self._debug("STEP_DONE", f"expanded_node={node.id} num_expansions={self.num_expansions} pq_size={len(pq)}")
