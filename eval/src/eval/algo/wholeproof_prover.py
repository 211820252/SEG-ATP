import asyncio
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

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
class WholeProofExecutionResult:
    leandojo_result: TacticResult
    raw_tactic: str
    segmented_tactics: List[str]
    executed_tactics: str
    num_segments_total: int
    num_segments_executed: int
    advanced: bool
    fully_executed: bool


class WholeProofProver(Prover):
    def __init__(
        self,
        repo_path: str,
        prover_id: int,
        leandojo_kwargs: Dict,
        result_dir: str,
        search_kwargs: Dict,
    ):
        super().__init__(repo_path, prover_id, leandojo_kwargs, result_dir)

        self.num_rounds: int = search_kwargs.get("num_rounds", 1)
        self.samples_per_round: int = search_kwargs.get(
            "samples_per_round",
            search_kwargs.get("beam_size", 8),
        )
        self.max_token_budget: Optional[int] = search_kwargs.get("max_token_budget")

    def seg_proof(self, proof: str) -> List[str]:
        proof_lines = [line.rstrip() for line in proof.splitlines() if line.strip() != ""]

        def count_indent(line: str) -> int:
            return len(line) - len(line.lstrip(" "))

        indents = [count_indent(line) for line in proof_lines]
        min_indent = min(indents) if indents else 0
        proof_lines = [line[min_indent:] for line in proof_lines]

        if not proof_lines or proof_lines[0].startswith(" "):
            return []

        def merge_lines_by_prefix(lines: List[str], prefix: str) -> List[str]:
            result: List[str] = []
            current_block: List[str] = []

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

        def merge_lines_by_suffix(lines: List[str], suffix: str) -> List[str]:
            result: List[str] = []
            current_block: List[str] = []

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

    async def run_tactics(
        self,
        state: TacticState,
        tactics: str,
    ) -> Optional[WholeProofExecutionResult]:
        tactics_list = self.seg_proof(tactics)
        current_state = state
        executed_tactics: List[str] = []

        if not tactics_list:
            return None

        for tactic in tactics_list:
            next_state = await self._run_tactic(current_state, tactic)
            executed_tactics.append(tactic)

            if isinstance(next_state, (LeanError, ProofGivenUp)):
                if len(executed_tactics) == 1:
                    return WholeProofExecutionResult(
                        leandojo_result=next_state,
                        raw_tactic=tactics,
                        segmented_tactics=tactics_list,
                        executed_tactics="\n".join(executed_tactics),
                        num_segments_total=len(tactics_list),
                        num_segments_executed=0,
                        advanced=False,
                        fully_executed=False,
                    )
                return WholeProofExecutionResult(
                    leandojo_result=current_state,
                    raw_tactic=tactics,
                    segmented_tactics=tactics_list,
                    executed_tactics="\n".join(executed_tactics[:-1]),
                    num_segments_total=len(tactics_list),
                    num_segments_executed=len(executed_tactics) - 1,
                    advanced=True,
                    fully_executed=False,
                )
            if isinstance(next_state, ProofFinished):
                return WholeProofExecutionResult(
                    leandojo_result=next_state,
                    raw_tactic=tactics,
                    segmented_tactics=tactics_list,
                    executed_tactics="\n".join(executed_tactics),
                    num_segments_total=len(tactics_list),
                    num_segments_executed=len(executed_tactics),
                    advanced=True,
                    fully_executed=True,
                )

            current_state = next_state

        return WholeProofExecutionResult(
            leandojo_result=current_state,
            raw_tactic=tactics,
            segmented_tactics=tactics_list,
            executed_tactics="\n".join(executed_tactics),
            num_segments_total=len(tactics_list),
            num_segments_executed=len(executed_tactics),
            advanced=True,
            fully_executed=True,
        )

    async def _search(self) -> None:
        start_time = time.time()
        self.advanced_tactic_cnt = 0
        self.advanced_tactic_token = 0
        self.fully_executed_tactic_cnt = 0
        self.fully_executed_tactic_token = 0

        try:
            await self._step(self.root)
        except (asyncio.TimeoutError, asyncio.CancelledError, DojoCrashError):
            self.total_elapsed_time = time.time() - start_time
            raise

        self.total_elapsed_time = time.time() - start_time

    async def _step(self, node: UnsolvedNode) -> None:
        assert isinstance(node, UnsolvedNode), "Can only expand unsolved nodes"
        assert isinstance(node.leandojo_state, TacticState), "Search node must have a valid tactic state"

        for _ in range(self.num_rounds):
            prev_tactic_token = self.tactic_token
            suggestions = await self._generate_tactics(
                leandojo_state=node.leandojo_state,
                mode="sampling",
                kwargs={"n": self.samples_per_round},
            )
            batch_raw_token = self.tactic_token - prev_tactic_token

            for tactics, logprob, norm_logprob in suggestions:
                result = await self.run_tactics(
                    state=node.leandojo_state,
                    tactics=tactics,
                )
                if result is None:
                    continue

                leandojo_new_state = result.leandojo_result
                executed_tactics = result.executed_tactics
                executed_tactic_tokens = len(
                    self.tokenizer.encode(executed_tactics, add_special_tokens=False)
                )

                if result.advanced:
                    self.advanced_tactic_cnt += 1
                    self.advanced_tactic_token += executed_tactic_tokens
                if result.fully_executed:
                    self.fully_executed_tactic_cnt += 1
                    self.fully_executed_tactic_token += executed_tactic_tokens

                if isinstance(leandojo_new_state, ProofFinished):
                    new_node = SolvedNode(leandojo_state=leandojo_new_state)
                elif type(leandojo_new_state) in (LeanError, ProofGivenUp):
                    new_node = InvalidNode(leandojo_state=leandojo_new_state)
                else:
                    assert isinstance(
                        leandojo_new_state, TacticState
                    ), f"Expected TacticState, got {type(leandojo_new_state)}"
                    new_node = UnsolvedNode(
                        leandojo_state=leandojo_new_state,
                        cum_logprob=node.cum_logprob + logprob,
                    )

                self.tree_nodes[leandojo_new_state.id] = new_node
                edge = Edge(
                    src=node,
                    dst=new_node,
                    tactic=executed_tactics,
                    raw_tactic=result.raw_tactic,
                    segmented_tactics=result.segmented_tactics,
                    num_segments_total=result.num_segments_total,
                    num_segments_executed=result.num_segments_executed,
                    logprob=logprob,
                    norm_logprob=norm_logprob,
                )
                new_node.in_edge = edge
                node.out_edges.append(edge)

                if isinstance(new_node, SolvedNode):
                    self.num_expansions = 1
                    return

            if (
                self.max_token_budget is not None
                and batch_raw_token > 0
                and self.tactic_token >= self.max_token_budget
            ):
                self.num_expansions = 1
                return

        self.num_expansions = 1
