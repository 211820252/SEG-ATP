import asyncio
import heapq
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from dojo import (
    DojoCrashError,
    LeanError,
    ProofFinished,
    ProofGivenUp,
    TacticResult,
    TacticState,
)

from eval.algo.goal_rollout_best_first_prover import GoalRolloutBestFirstProver
from eval.tree import Edge, InvalidNode, Node, SolvedNode, UnsolvedNode


@dataclass
class RolloutResult:
    leandojo_result: TacticResult
    executed_tactics: List[str]
    cum_logprob: float


class InternLMGoalRolloutBestFirstProver(GoalRolloutBestFirstProver):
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

    def _get_node_tactics(self, node: UnsolvedNode) -> List[str]:
        tactics: List[str] = []
        current: Optional[Node] = node

        while current is not None and current.in_edge is not None:
            edge_tactics = [t.strip() for t in current.in_edge.tactic.split("\n") if t.strip()]
            tactics.extend(reversed(edge_tactics))
            current = current.in_edge.src

        tactics.reverse()
        return tactics

    def _build_internlm_prompt(
        self,
        node: UnsolvedNode,
        state: TacticState,
        extra_tactics: Optional[List[str]] = None,
    ) -> str:
        theorem_name = self._get_theorem_name()
        proof_tactics = self._get_node_tactics(node)
        if extra_tactics:
            proof_tactics.extend(t.strip() for t in extra_tactics if t.strip())

        proof_before = "\n".join(proof_tactics)
        state_before = state.pp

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

    async def _generate_tactics_for_prompt(
        self,
        prompt: str,
        kwargs: Optional[Dict] = None,
    ) -> List[Tuple[str, float, float]]:
        start_time = time.time()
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

    async def _generate_with_budget_for_context(
        self,
        node: UnsolvedNode,
        state: TacticState,
        num_samples: int,
        extra_tactics: Optional[List[str]] = None,
    ) -> List[Tuple[str, float, float]]:
        actual_num_samples = self._consume_budget(num_samples)
        if actual_num_samples <= 0:
            return []

        prompt = self._build_internlm_prompt(node, state, extra_tactics)
        return await self._generate_tactics_for_prompt(
            prompt=prompt,
            kwargs={
                "n": actual_num_samples,
                "temperature": self.internlm_temperature,
                "max_tokens": self.internlm_max_tokens,
                "stop": self.internlm_stop,
                "top_k": self.internlm_top_k,
                "top_p": self.internlm_top_p,
                "repetition_penalty": self.internlm_repetition_penalty,
            },
        )

    async def _continue_rollout(
        self,
        node: UnsolvedNode,
        state: TacticState,
        executed_tactics: List[str],
        cum_logprob: float,
        rollout_steps: int,
    ) -> RolloutResult:
        current_state = state
        current_executed_tactics = list(executed_tactics)
        current_cum_logprob = cum_logprob
        current_rollout_steps = rollout_steps

        while current_rollout_steps < self.rollout_max_steps:
            rollout_suggestions = await self._generate_with_budget_for_context(
                node=node,
                state=current_state,
                num_samples=1,
                extra_tactics=current_executed_tactics,
            )
            if not rollout_suggestions:
                break

            next_tactic, next_logprob, _ = rollout_suggestions[0]
            next_state = await self._run_tactic(current_state, next_tactic)

            if isinstance(next_state, (LeanError, ProofGivenUp)):
                return RolloutResult(
                    leandojo_result=current_state,
                    executed_tactics=current_executed_tactics,
                    cum_logprob=current_cum_logprob,
                )

            current_executed_tactics.append(next_tactic)
            current_cum_logprob += next_logprob
            current_rollout_steps += 1

            if isinstance(next_state, ProofFinished):
                return RolloutResult(
                    leandojo_result=next_state,
                    executed_tactics=current_executed_tactics,
                    cum_logprob=current_cum_logprob,
                )

            assert isinstance(next_state, TacticState), f"Expected TacticState, got {type(next_state)}"
            current_state = next_state

            if self.remaining_budget is not None and self.remaining_budget <= 0:
                break

        return RolloutResult(
            leandojo_result=current_state,
            executed_tactics=current_executed_tactics,
            cum_logprob=current_cum_logprob,
        )

    async def _rollout_from_candidate(
        self,
        node: UnsolvedNode,
        state: TacticState,
        tactic: str,
        logprob: float,
    ) -> RolloutResult:
        first_result = await self._run_tactic(state, tactic)

        if isinstance(first_result, (LeanError, ProofGivenUp)):
            return RolloutResult(
                leandojo_result=first_result,
                executed_tactics=[tactic],
                cum_logprob=logprob,
            )

        executed_tactics = [tactic]
        cum_logprob = logprob

        if isinstance(first_result, ProofFinished):
            return RolloutResult(
                leandojo_result=first_result,
                executed_tactics=executed_tactics,
                cum_logprob=cum_logprob,
            )

        assert isinstance(first_result, TacticState), f"Expected TacticState, got {type(first_result)}"

        if first_result.num_goals == state.num_goals:
            return RolloutResult(
                leandojo_result=first_result,
                executed_tactics=executed_tactics,
                cum_logprob=cum_logprob,
            )

        if self.rollout_max_steps <= 1:
            return RolloutResult(
                leandojo_result=first_result,
                executed_tactics=executed_tactics,
                cum_logprob=cum_logprob,
            )

        return await self._continue_rollout(
            node=node,
            state=first_result,
            executed_tactics=executed_tactics,
            cum_logprob=cum_logprob,
            rollout_steps=1,
        )

    async def _step(self, node: UnsolvedNode, pq: List) -> None:
        assert isinstance(node, UnsolvedNode), "Can only expand unsolved nodes"
        assert isinstance(node.leandojo_state, TacticState), "Search node must have a valid tactic state"

        suggestions = await self._generate_with_budget_for_context(
            node=node,
            state=node.leandojo_state,
            num_samples=self.beam_size,
        )
        if not suggestions:
            return

        for tactic, logprob, norm_logprob in suggestions:
            result = await self._rollout_from_candidate(
                node=node,
                state=node.leandojo_state,
                tactic=tactic,
                logprob=logprob,
            )

            leandojo_new_state = result.leandojo_result
            edge_tactic = "\n".join(result.executed_tactics)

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
                    cum_logprob=node.cum_logprob + result.cum_logprob,
                )
                self.vis_cnt[leandojo_new_state.pp] = self.vis_cnt.get(leandojo_new_state.pp, 0) + 1
                heapq.heappush(pq, (self.vis_cnt[leandojo_new_state.pp], -new_node.cum_logprob, new_node))

            self.tree_nodes[leandojo_new_state.id] = new_node
            edge = Edge(
                src=node,
                dst=new_node,
                tactic=edge_tactic,
                logprob=result.cum_logprob,
                norm_logprob=norm_logprob,
            )
            new_node.in_edge = edge
            node.out_edges.append(edge)

            if isinstance(new_node, SolvedNode):
                pq.clear()
                break

        self.num_expansions += 1
