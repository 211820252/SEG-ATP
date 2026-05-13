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

from eval.prover import Prover
from eval.tree import Edge, InvalidNode, SolvedNode, UnsolvedNode


@dataclass
class RolloutResult:
    leandojo_result: TacticResult
    executed_tactics: List[str]
    cum_logprob: float


class GoalRolloutBestFirstProver(Prover):
    def __init__(
        self,
        repo_path: str,
        prover_id: int,
        leandojo_kwargs: Dict,
        result_dir: str,
        search_kwargs: Dict,
    ):
        super().__init__(repo_path, prover_id, leandojo_kwargs, result_dir)

        self.max_expansions: Optional[int] = search_kwargs.get("max_expansions", None)
        self.beam_size: int = search_kwargs.get("beam_size", 8)
        self.rollout_max_steps: int = search_kwargs.get("rollout_max_steps", 3)

    async def _search(self):
        start_time = time.time()
        pq = []
        self.vis_cnt: Dict[str, int] = {}
        self.remaining_budget: Optional[int] = None
        if self.max_expansions is not None:
            self.remaining_budget = self.max_expansions * self.beam_size

        self.vis_cnt[self.root.leandojo_state.pp] = 1
        heapq.heappush(pq, (self.vis_cnt[self.root.leandojo_state.pp], -self.root.cum_logprob, self.root))

        while pq:
            if self.remaining_budget is not None and self.remaining_budget <= 0:
                break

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

    def _consume_budget(self, amount: int) -> int:
        if self.remaining_budget is None:
            return amount
        actual = min(amount, self.remaining_budget)
        self.remaining_budget -= actual
        return actual

    async def _generate_with_budget(
        self,
        leandojo_state: TacticState,
        num_samples: int,
    ) -> List[Tuple[str, float, float]]:
        actual_num_samples = self._consume_budget(num_samples)
        if actual_num_samples <= 0:
            return []

        return await self._generate_tactics(
            leandojo_state=leandojo_state,
            mode="sampling",
            kwargs={"n": actual_num_samples},
        )

    async def _continue_rollout(
        self,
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
            rollout_suggestions = await self._generate_with_budget(current_state, 1)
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
            state=first_result,
            executed_tactics=executed_tactics,
            cum_logprob=cum_logprob,
            rollout_steps=1,
        )

    async def _step(self, node: UnsolvedNode, pq: List) -> None:
        assert isinstance(node, UnsolvedNode), "Can only expand unsolved nodes"
        assert isinstance(node.leandojo_state, TacticState), "Search node must have a valid tactic state"

        suggestions = await self._generate_with_budget(
            leandojo_state=node.leandojo_state,
            num_samples=self.beam_size,
        )
        if not suggestions:
            return

        for tactic, logprob, norm_logprob in suggestions:
            result = await self._rollout_from_candidate(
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
                assert isinstance(leandojo_new_state, TacticState), f"Expected TacticState, got {type(leandojo_new_state)}"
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
