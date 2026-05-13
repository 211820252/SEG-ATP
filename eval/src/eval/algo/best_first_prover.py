import asyncio
import logging
import time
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

class BestFirstProver(Prover):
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
        
        # generate tactics by LLM
        suggestions = await self._generate_tactics(
            leandojo_state=node.leandojo_state,
            mode="sampling",
            kwargs={
                "n": self.beam_size,
            }
        )

        # expand the search node
        for tactic, logprob, norm_logprob in suggestions:
            leandojo_new_state = await self._run_tactic(
                node.leandojo_state, tactic
            )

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
                tactic=tactic, 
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