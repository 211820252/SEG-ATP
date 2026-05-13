import os
import math
from graphviz import Digraph
from collections import defaultdict
from abc import ABC
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, List, Set, Dict
from dojo import (
    TacticResult,
    TacticState,
    ProofFinished,
    LeanError,
    ProofGivenUp,
)

# =============================
# Enum Definition
# =============================
class Status(Enum):
    """Status of a node in the search tree."""
    SOLVED = 0
    UNSOLVED = 1
    INVALID = 2

# =============================
# Base Node Class
# =============================
@dataclass
class Node(ABC):
    """
    Abstract base class for a node in the search tree.
    """
    leandojo_state: TacticResult
    status: Optional[Status] = None
    is_terminal: Optional[bool] = None
    depth: Optional[int] = None
    in_edge: Optional['Edge'] = None

    @property
    def id(self) -> int:
        return self.leandojo_state.id
    
    def __str__(self):
        leandojo_state = self.leandojo_state.pp if isinstance(self.leandojo_state, TacticState) else self.leandojo_state.__class__.__name__
        return f"Node(id={self.id}, status={self.status}, is_terminal={self.is_terminal}, depth={self.depth}), leandojo_state={leandojo_state})"

# =============================
# Edge Class
# =============================
@dataclass(eq=False)
class Edge:
    """
    An edge in the search tree, representing a tactic.
    """
    src: Node
    dst: Node
    tactic: str
    raw_tactic: Optional[str] = None
    segmented_tactics: Optional[List[str]] = None
    num_segments_total: Optional[int] = None
    num_segments_executed: Optional[int] = None
    logprob: Optional[float] = None
    norm_logprob: Optional[float] = None

# =============================
# Solved Node
# =============================
@dataclass
class SolvedNode(Node):
    """
    A node in the search tree that has been solved.
    """
    def __post_init__(self):
        self.status = Status.SOLVED
        self.is_terminal = True

# =============================
# Invalid Node
# =============================
@dataclass
class InvalidNode(Node):
    """
    A node in the search tree that is invalid.
    """
    def __post_init__(self):
        self.status = Status.INVALID
        self.is_terminal = True

# =============================
# Unsolved Node
# =============================
@dataclass
class UnsolvedNode(Node):
    """
    A node in the search tree that has not been solved.
    """
    out_edges: List[Edge] = field(default_factory=list)
    cum_logprob: float = 0.0

    def __lt__(self, other: 'UnsolvedNode') -> bool:
        return self.id < other.id

    def is_ancestor_of(self, potential_descendant: Node) -> bool:
        if self.id == potential_descendant.id:
            return True
        if isinstance(self, UnsolvedNode) and self.out_edges:
            for edge in self.out_edges:
                if isinstance(edge.dst, UnsolvedNode) and edge.dst.is_ancestor_of(potential_descendant):
                    return True
        return False

def set_node_attrs(root: UnsolvedNode) -> None:
    assert isinstance(root, UnsolvedNode), "Root must be an UnsolvedNode"
    
    def dfs(u: UnsolvedNode) -> None:
        if not u.out_edges:
            u.status = Status.UNSOLVED
            u.is_terminal = True
            return 
        
        u.is_terminal = False

        for edge in u.out_edges:
            v = edge.dst
            v.depth = u.depth + 1
            if isinstance(v, UnsolvedNode):
                dfs(v)
        
        children_statuses = [edge.dst.status for edge in u.out_edges]
        if any(status == Status.SOLVED for status in children_statuses):
            u.status = Status.SOLVED
        elif all(status == Status.INVALID for status in children_statuses):
            u.status = Status.INVALID
        else:
            u.status = Status.UNSOLVED
    
    dfs(root)

def get_proof(root: UnsolvedNode) -> Optional[List[str]]:
    """
    Extract the proof (sequence of tactics) from the search tree if a solution exists.
    Must be called after `set_node_attrs`
    """
    assert isinstance(root, UnsolvedNode), "Root must be an UnsolvedNode"

    if root.status != Status.SOLVED:
        return None  # No proof exists

    proof: List[str] = []

    cur_node: Node = root
    while not cur_node.is_terminal:
        assert isinstance(cur_node, UnsolvedNode), "Current node must be an UnsolvedNode"
        next_edge: Optional[Edge] = None
        for edge in cur_node.out_edges:
            if edge.dst.status == Status.SOLVED:
                next_edge = edge
                break
        assert next_edge is not None, "No valid next edge found in a solved path"
        proof.append(next_edge.tactic)
        cur_node = next_edge.dst

    return proof

def get_tree_info(
    root: UnsolvedNode, 
    repo_path: str, 
    file_path: str, 
    theorem_name: str
) -> Dict:
    '''
    Must be called after `set_node_attrs`
    '''
    nodes_data = []
    edges_data = []

    def dfs(node: Node) -> None:
        node_id = node.id

        # Serialize node data
        if isinstance(node.leandojo_state, TacticState):
            state = node.leandojo_state.pp
        elif isinstance(node.leandojo_state, LeanError):
            state = node.leandojo_state.error
        else: # ProofFinished or ProofGivenUp
            state = node.leandojo_state.__class__.__name__

        node_data = {
            "id": node_id,
            "type": node.__class__.__name__,
            "status": node.status.name,
            "is_terminal": node.is_terminal,
            "leandojo_state": state,
        }

        nodes_data.append(node_data)

        if isinstance(node, UnsolvedNode) and node.out_edges:
            for edge in node.out_edges:
                edge_data = {
                    "src": edge.src.id,
                    "dst": edge.dst.id,
                    "tactic": edge.tactic,
                    "logprob": edge.logprob,
                    "norm_logprob": edge.norm_logprob,
                }
                if edge.raw_tactic is not None:
                    edge_data["raw_tactic"] = edge.raw_tactic
                if edge.segmented_tactics is not None:
                    edge_data["segmented_tactics"] = edge.segmented_tactics
                if edge.num_segments_total is not None:
                    edge_data["num_segments_total"] = edge.num_segments_total
                if edge.num_segments_executed is not None:
                    edge_data["num_segments_executed"] = edge.num_segments_executed
                edges_data.append(edge_data)
                dfs(edge.dst)

    dfs(root)

    # Combine nodes and edges into a single dictionary
    tree_data = {
        "repo_path": str(repo_path),
        "file_path": str(file_path),
        "theorem_name": theorem_name,
        "nodes": nodes_data,
        "edges": edges_data,
    }

    return tree_data

def visualize_search_tree(
    root: UnsolvedNode,
    visual_dir: str,
    thm_name: str,
    actor_id: int
):
    """
    Must be called after `set_node_attrs`
    """

    node_list: List[Node] = []
    def get_all_nodes(node: Node) -> None:
        node_list.append(node)

        if isinstance(node, UnsolvedNode) and node.out_edges:
            for edge in node.out_edges:
                get_all_nodes(edge.dst)
    
    get_all_nodes(root)

    def split_text(text, max_len=30):
        max_total_len = 3 * max_len
        if len(text) > max_total_len:
            text = text[:max_total_len - 3] + "..."
        lines = [text[i:i + max_len] for i in range(0, len(text), max_len)]
        return "\n".join(lines)

    def _draw(filename: str, simple: bool):
        dot = Digraph(comment="proof_search_tree")
        dot.attr(rankdir="TB", size="8")
        depth_to_nodes = defaultdict(list)
        # draw nodes
        for node in node_list:
            label = ""
            color = "black"
            shape = "ellipse"
            fillcolor = "white"
            style = "solid"
            penwidth = 1
            fontsize = 10
            depth = node.depth

            if isinstance(node, UnsolvedNode):
                if simple:
                    label = f"id={node.id}\nstatus={node.status.name}"
                else:
                    label = f"id={node.id}\nstatus={node.status.name}\ncum_logprob={node.cum_logprob:.2f}"
                shape = "box"
            elif isinstance(node, SolvedNode):
                label = f"✓Proof\nid={node.id}"
                color = "green"
                fillcolor = "green"
                style = "filled"
                penwidth = 3
                fontsize = 14
            elif isinstance(node, InvalidNode):
                label = f"✗LeanError\nid={node.id}"
                color = "red"

            dot.node(
                str(node.id), 
                label=label, 
                color=color, 
                shape=shape,
                penwidth=str(penwidth), 
                fontsize=str(fontsize),
                fillcolor=fillcolor,
                style=style
            )
            depth_to_nodes[depth].append(str(node.id))

        for depth, node_ids in depth_to_nodes.items():
            with dot.subgraph() as s:
                s.attr(rank='same')
                for nid in node_ids:
                    s.node(nid)

        # draw edges
        for node in node_list:
            if isinstance(node, UnsolvedNode) and node.out_edges:
                for edge in node.out_edges:
                    if edge.dst.status == Status.SOLVED:
                        edge_color = "green"
                        edge_style = "solid"
                        penwidth = "2"
                    elif edge.dst.status == Status.INVALID:
                        edge_color = "red"
                        edge_style = "solid"
                        penwidth = "2"
                    else:
                        edge_color = "black"
                        edge_style = "solid"
                        penwidth = "1"

                    dot.edge(
                        str(edge.src.id), 
                        str(edge.dst.id),
                        label=f"{edge.norm_logprob:.2f}" if simple else f"{split_text(edge.tactic)}\n{edge.norm_logprob:.2f}",
                        color=edge_color, 
                        style=edge_style, 
                        penwidth=penwidth
                    )
        
        dot.render(
            filename=filename, 
            directory=visual_dir, 
            format='pdf', 
            cleanup=True
        )
    
    try:
        _draw(thm_name + "_simple", True)
        _draw(thm_name + "_detail", False)
    except Exception:
        pass
