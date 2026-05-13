import asyncio
import logging
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Union
import torch
import math
import os
import json 
import heapq
from dojo import (
    TacticResult,
    TracedTheorem,
    Dojo,
    DojoCrashError,
    DojoInitError,
    LeanError,
    TacticState,
    ProofFinished,
    ProofGivenUp,
)

from eval.prover import Prover

from eval.tree import (
    Status,
    SolvedNode,
    UnsolvedNode,
    InvalidNode,
    Edge,
)


@dataclass
class SegExecutionResult:
    leandojo_result: TacticResult
    raw_tactic: str
    segmented_tactics: List[str]
    executed_tactics: str
    num_segments_total: int
    num_segments_executed: int
    advanced: bool
    fully_executed: bool

class SegBestFirstProver(Prover):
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
            
    async def _search(self):
        start_time = time.time()
        pq = []  # a heap
        self.vis_cnt: Dict[str, int] = {} # map from pp to visit count
        self.advanced_tactic_cnt = 0  # Number of deduplicated tactic candidates whose segmented execution succeeds for at least one segment.
        self.advanced_tactic_token = 0  # Total tokens in the successfully executed prefix of deduplicated tactic candidates that advance by at least one segment.
        self.fully_executed_tactic_cnt = 0  # Number of deduplicated tactic candidates whose segmented tactics all execute successfully from start to finish.
        self.fully_executed_tactic_token = 0  # Total tokens in deduplicated tactic candidates whose full segmented tactic sequence executes successfully.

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

    def seg_proof(self, proof: str) -> List[str]:
        proof_lines = [line.rstrip() for line in proof.splitlines() if line.strip() != '']

        def count_indent(line):
            return len(line) - len(line.lstrip(' '))

        indents = [count_indent(line) for line in proof_lines]
        min_indent = min(indents) if indents else 0

        proof_lines = [line[min_indent:] for line in proof_lines]

        if not proof_lines or proof_lines[0].startswith(" "):
            return []
        
        def merge_lines_by_prefix(lines, prefix):
            result = []
            current_block = []

            for line in lines:
                if not line.startswith(prefix): # New block
                    if current_block:
                        result.append('\n'.join(current_block))
                    current_block = [line]
                else:
                    if not current_block:
                        return []  # Invalid
                    current_block.append(line)

            if current_block:
                result.append('\n'.join(current_block))

            return result

        proof_steps = merge_lines_by_prefix(proof_lines, ' ')
        proof_steps = merge_lines_by_prefix(proof_steps, '<;>')
        proof_steps = merge_lines_by_prefix(proof_steps, '}')
        proof_steps = merge_lines_by_prefix(proof_steps, ')')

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
                        result.append('\n'.join(current_block))
                        current_block = []
                    else:
                        result.append(line)

            if current_block:
                result.append('\n'.join(current_block))

            return result

        proof_steps = merge_lines_by_suffix(proof_steps, '<;>')
        proof_steps = merge_lines_by_suffix(proof_steps, '{')
        proof_steps = merge_lines_by_suffix(proof_steps, '(')

        return proof_steps

    async def run_tactics(
        self,
        state: TacticState,
        tactics: str,
    ) -> Optional[SegExecutionResult]:
        tactics_list = self.seg_proof(tactics)
        current_state = state
        executed_tactics = []

        if not tactics_list:
            return None

        for tactic in tactics_list:
            next_state = await self._run_tactic(current_state, tactic)
            executed_tactics.append(tactic)

            if isinstance(next_state, (LeanError, ProofGivenUp)):
                if len(executed_tactics) == 1:
                    return SegExecutionResult(
                        leandojo_result=next_state,
                        raw_tactic=tactics,
                        segmented_tactics=tactics_list,
                        executed_tactics='\n'.join(executed_tactics),
                        num_segments_total=len(tactics_list),
                        num_segments_executed=0,
                        advanced=False,
                        fully_executed=False,
                    )
                return SegExecutionResult(
                    leandojo_result=current_state,
                    raw_tactic=tactics,
                    segmented_tactics=tactics_list,
                    executed_tactics='\n'.join(executed_tactics[:-1]),
                    num_segments_total=len(tactics_list),
                    num_segments_executed=len(executed_tactics) - 1,
                    advanced=True,
                    fully_executed=False,
                )
            elif isinstance(next_state, ProofFinished):
                return SegExecutionResult(
                    leandojo_result=next_state,
                    raw_tactic=tactics,
                    segmented_tactics=tactics_list,
                    executed_tactics='\n'.join(executed_tactics),
                    num_segments_total=len(tactics_list),
                    num_segments_executed=len(executed_tactics),
                    advanced=True,
                    fully_executed=True,
                )
            else: # TacticState
                current_state = next_state

        return SegExecutionResult(
            leandojo_result=current_state,
            raw_tactic=tactics,
            segmented_tactics=tactics_list,
            executed_tactics='\n'.join(executed_tactics),
            num_segments_total=len(tactics_list),
            num_segments_executed=len(executed_tactics),
            advanced=True,
            fully_executed=True,
        )
            
    async def _step(self, node: UnsolvedNode, pq: List) -> None:        
        assert isinstance(node, UnsolvedNode), "Can only expand unsolved nodes"
        assert isinstance(node.leandojo_state, TacticState), "Search node must have a valid tactic state"
        
        # generate tactics by LLM
        suggestions = await self._generate_tactics(
            leandojo_state=node.leandojo_state,
            mode="sampling",
            kwargs={
                "n": self.beam_size,
            }
        )

        # expand the search node
        for tactics, logprob, norm_logprob in suggestions:
            result = await self.run_tactics(
                state=node.leandojo_state,
                tactics=tactics,
            )
            if result is None:
                continue
            leandojo_new_state = result.leandojo_result
            executed_tactics = result.executed_tactics
            executed_tactic_tokens = len(self.tokenizer.encode(executed_tactics, add_special_tokens=False))

            if result.advanced:
                self.advanced_tactic_cnt += 1
                self.advanced_tactic_token += executed_tactic_tokens
            if result.fully_executed:
                self.fully_executed_tactic_cnt += 1
                self.fully_executed_tactic_token += executed_tactic_tokens

            # proof finished
            if isinstance(leandojo_new_state, ProofFinished):
                new_node = SolvedNode(leandojo_state=leandojo_new_state)
            # invalid tactic
            elif type(leandojo_new_state) in (LeanError, ProofGivenUp):
                new_node = InvalidNode(leandojo_state=leandojo_new_state)
            # unsolved proof
            else:
                assert isinstance(leandojo_new_state, TacticState), f"Expected TacticState, got {type(leandojo_new_state)}"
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
                tactic=executed_tactics,
                raw_tactic=result.raw_tactic,
                segmented_tactics=result.segmented_tactics,
                num_segments_total=result.num_segments_total,
                num_segments_executed=result.num_segments_executed,
                logprob=logprob, 
                norm_logprob=norm_logprob
            )
            new_node.in_edge = edge
            node.out_edges.append(edge)

            # stop search if solved
            if isinstance(new_node, SolvedNode):
                pq.clear()  # clear the priority queue to stop search
                break

        self.num_expansions += 1
