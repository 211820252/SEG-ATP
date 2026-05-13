import re
import os
import json
import psutil
import pexpect
import tempfile
from loguru import logger
from pathlib import Path
from dataclasses import dataclass, field
from typing import Union, Tuple, List, Dict, Any, Optional, TextIO
from ..utils import working_directory
from ..data_extraction.traced_data import TracedTheorem, get_code_without_comments
from ..errors import DojoInitError, DojoTacticTimeoutError, DojoCrashError
from ..constants import (
    _SPACE_REGEX,
    _CASE_REGEX,
    _DECL_REGEX,
)

@dataclass(frozen=False)
class Declaration:
    ident: str
    lean_type: str

    def __post_init__(self) -> None:
        assert _SPACE_REGEX.search(self.ident) is None

    def __str__(self) -> str:
        return f"{self.ident} : {self.lean_type}"

def _parse_local_context(ctx_pp: str) -> List[Declaration]:
    m = _CASE_REGEX.match(ctx_pp)
    if m is not None:
        ctx_pp = ctx_pp[m.end() :]

    decls = []
    for m in _DECL_REGEX.finditer("\n" + ctx_pp + "⊢"):
        lean_type = m["lean_type"].strip()
        if lean_type.endswith(","):
            lean_type = lean_type[:-1].strip()
        for ident in m["idents"].strip().split():
            decls.append(Declaration(ident.strip(), lean_type))
    return decls

@dataclass(frozen=False)
class Goal:
    pp: str
    declarations: List[Declaration] = field(init=False, compare=False, repr=False)
    conclusion: str = field(init=False, compare=False)

    def __post_init__(self) -> None:
        assert self.pp.count("⊢") == 1
        ctx, conclusion = self.pp.split("⊢")
        object.__setattr__(self, "declarations", _parse_local_context(ctx))
        object.__setattr__(self, "conclusion", conclusion.strip())

@dataclass(frozen=False)
class TacticState:
    pp: str
    id: int = field(compare=False)
    message: Optional[str] = field(default=None, compare=False)
    goals: List[Goal] = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        goals = self.parse_goals()
        object.__setattr__(self, "goals", goals)

    @property
    def num_goals(self) -> int:
        return len(self.goals)

    @property
    def pp1(self) -> str:
        return self.goals[0].pp

    def parse_goals(self) -> List[Goal]:
        raw_goals = self.pp.split("\n\n")

        valid_goals = [g for g in raw_goals if g.strip() and g.count('⊢') == 1]
        assert len(raw_goals) == len(valid_goals), "Some goals are empty or invalid."

        num_goals = len(valid_goals)
        assert num_goals >= 1, "No valid goals found."

        # valid_goals = [re.sub(r'^\s*case .*\n?', "", g).strip() for g in valid_goals]
        valid_goals = [re.sub(r'^\s*this.*? : True\n?', "", g, flags=re.MULTILINE).strip() for g in valid_goals]

        goals = [Goal(pp=g) for g in valid_goals]

        return goals

@dataclass(frozen=False)
class ProofFinished:
    id: int
    message: Optional[str] = field(default=None, compare=False)

@dataclass(frozen=False)
class ProofGivenUp:
    id: int

@dataclass(frozen=False)
class LeanError:
    id: int
    error: str

NormalResult = Union[
    TacticState,
    ProofFinished
]

InvalidResult = Union[
    LeanError,
    ProofGivenUp,
]

TacticResult = Union[
    TacticState,
    ProofFinished,
    LeanError,
    ProofGivenUp,
]

def kill_descendants(pid: int) -> None:
    try:
        _kill_descendants(psutil.Process(pid))
    except psutil.NoSuchProcess:
        pass

def _kill_descendants(proc: psutil.Process) -> None:
    for child in proc.children():
        _kill_descendants(child)
    try:
        proc.kill()
    except psutil.NoSuchProcess:
        pass

class Dojo:
    root_dir: Path = None
    entry: Union[Tuple[TracedTheorem, int], Tuple[str, str]] = None
    leandojo_tactic_timeout: int = 30
    leandojo_num_threads: int = 1
    leandojo_memory_limit_gb: int = 32

    modified_file: TextIO = None
    proc: pexpect.spawn = None

    id2tr: Dict[int, TacticResult] = None
    id2sid: Dict[int, int] = None
    in_edge: Dict[int, Optional[Tuple[int, str]]] = None

    normal_tr_cnt: int = 0
    invalid_result_cnt: int = 0
    
    def __init__(
        self, 
        root_dir: Union[Path, str], 
        entry: Union[TracedTheorem, Tuple[str, str]], 
        leandojo_tactic_timeout: int = 30,
        leandojo_num_threads: int = 1,
        leandojo_memory_limit_gb: int = 32
    ) -> None:
        self.root_dir = Path(root_dir)
        self.entry = entry

        self.leandojo_tactic_timeout = leandojo_tactic_timeout
        self.leandojo_num_threads = leandojo_num_threads
        self.leandojo_memory_limit_gb = leandojo_memory_limit_gb

        self.id2tr = {}
        self.id2sid = {}
        self.in_edge = {}

    def spawn_lean_pexpect(self) -> None:
        if isinstance(self.entry, TracedTheorem):
            traced_theorem = self.entry
            self._set_modified_file_by_traced_theorem(traced_theorem)
        else:
            theorem_name, code = self.entry
            self._set_modified_file_by_code(theorem_name, code)

        self._spawn_lean_pexpect()

    def _set_modified_file_by_traced_theorem(self, traced_theorem: TracedTheorem) -> None:
        os.makedirs(traced_theorem.abs_path.parent / "temp_files", exist_ok=True)
        self.modified_file = tempfile.NamedTemporaryFile(
            "wt",
            prefix=traced_theorem.path.stem,
            suffix=traced_theorem.path.suffix,
            dir=traced_theorem.abs_path.parent / "temp_files",
            delete=False,
        ).__enter__()   

        proof_start, proof_end = traced_theorem.locate_proof()
        lean_file = traced_theorem.theorem.file

        code_proof = "by\n  lean_dojo_repl\n  sorry\n"
        code_before_theorem = get_code_without_comments(
            lean_file, lean_file.start_pos, traced_theorem.start, traced_theorem.traced_file.comments
        )
        
        code_thereom = get_code_without_comments(
            lean_file, traced_theorem.start, proof_start, traced_theorem.traced_file.comments
        ).strip()
        
        if code_thereom.endswith(" where"):
            raise DojoInitError(
                "Cannot interact with theorems with the `where` keyword."
            )
        
        code_thereom += " " if code_thereom.endswith(":=") else " := "
        modified_code = (
            "import Lean4Repl\n"
            + code_before_theorem
            + "\n\nset_option maxHeartbeats 0 in\n"
            + code_thereom
            + code_proof
            + lean_file[proof_end:]
        )

        self.modified_file.write(modified_code)
        self.modified_file.flush()
        self.modified_file.close()

    def _set_modified_file_by_code(self, theorem_name: str, code: str) -> None:
        os.makedirs(self.root_dir / "temp_files", exist_ok=True)
        self.modified_file = tempfile.NamedTemporaryFile(
            "wt",
            prefix="tmp_thm",
            suffix=".lean",
            dir=self.root_dir / "temp_files",
            delete=False,
        )

        # Helper function to extract theorem statement, eg: "theorem foo (a b : Nat) : a + b = b + a :="
        def extract_statement(input_string: str) -> str:
            match = re.match(r"^(.*?:=)", input_string, re.DOTALL)
            if match:
                return match.group(1).strip()
            raise ValueError("No match found for theorem statement.")

        modified_code = code

        modified_code = (
            "import Mathlib\n"
            + "import Aesop\n"
            + "import Lean4Repl\n"
            + "open BigOperators Real Nat Topology Rat\n"
            + "set_option maxHeartbeats 0\n\n"
            + extract_statement(code)
            + " by\n  lean_dojo_repl\n  sorry\n"
        )

        self.modified_file.write(modified_code)
        self.modified_file.flush()
        self.modified_file.close()

    def _spawn_lean_pexpect(self) -> None:
        with working_directory(self.root_dir):
            memory_limit = 1024 * self.leandojo_memory_limit_gb
            modified_file_path = Path(self.modified_file.name).relative_to(self.root_dir)
            cmd = f"lake env lean --threads={self.leandojo_num_threads} --memory={memory_limit} {modified_file_path}"
            try:
                self.proc = pexpect.spawn(
                    cmd, timeout=self.leandojo_tactic_timeout, encoding="utf-8", echo=False
                ) 
            except Exception as e:
                raise DojoInitError(f"Failed to spawn lean process: {repr(e)}")
        
        try:
            res, msg = self._read_next_line()
            res = json.loads(res)
            res["message"] = msg
        except Exception as e:
            if isinstance(self.entry, TracedTheorem) and self.entry.traced_file.has_prelude:
                raise DojoInitError(
                    "Currently LeanDojo does not support interacting with proofs in prelude files."
                )
            elif isinstance(e, EOFError):
                raise DojoInitError(f"Unexpected EOF during getting init_state: {repr(e)}")
            elif isinstance(e, pexpect.TIMEOUT):
                raise DojoInitError("The current timeout setting is insufficient to compile the Lean file and obtain the initial state. Please increase the timeout duration.")
            else:
                raise DojoInitError(repr(e))
        
        if res["error"]:
            raise DojoInitError(f"Error occurred during getting init_state: {res['error']}")
        if res["tacticState"] == "no goals":
            raise DojoInitError("The goal of the theorem can't be 'no goals'")
        
        assert res["sid"] == 0, "Initial state sid must be 0."

        if self.init_state is None:
            self.id2tr[0] = TacticState(
                pp=self._post_process(res["tacticState"]),
                id=0,
                message=res["message"],
            )
            self.in_edge[0] = None
        self.id2sid[0] = 0

    def _check_alive(self) -> None:
        if self.proc.isalive():
            return
        exit_code = self.proc.exitstatus
        output = self.proc.before if hasattr(self.proc, "before") else ""
        raise EOFError(f"Process crashed (exit code: {exit_code}). Output before crash: {output}")

    def _read_next_line(self) -> Tuple[str, str]:
        _REPL_PROMPT = "REPL>"
        msg: List[str] = []
        while True:
            try:
                index = self.proc.expect(["\n", f"{_REPL_PROMPT}.*?\n"])
                if index == 0:
                    if self.proc.before == "":
                        raise EOFError("Unexpected EOF: subprocess output was empty before newline.")
                    else:
                        msg.append(self.proc.before.strip())
                        continue
                self._check_alive()
                res = self.proc.match.string[len(_REPL_PROMPT) :].strip()
                return res, "\n".join(msg) + self.proc.before
            except pexpect.EOF as e:
                raise EOFError(f"Subprocess unexpectedly closed (pexpect.EOF) during REPL interaction.")
            except pexpect.TIMEOUT:
                raise

    def _post_process(self, tactic_state: str) -> str:
        m = re.match(r"\d+ goals\n", tactic_state)
        if m is not None:
            return tactic_state[m.end() :]
        else:
            return tactic_state
    
    def _submit_request(self, req: str) -> Dict[str, Any]:
        self._check_alive()
        self.proc.sendline(req)
        res, msg = self._read_next_line()
        result: Dict[str, Any] = json.loads(res)
        result["message"] = msg
        return result

    def run_tac(
        self, 
        state: TacticState, 
        tactic: str,
        restore_on_failure: bool = True
    ) -> Optional[TacticResult]:
        try:
            assert self.proc is not None, "Lean process is not running."
            assert isinstance(state, TacticState), "Invalid tactic state."
            assert isinstance(tactic, str), "Tactic must be a string."
            return self._run_tac(state.id, tactic, restore_on_failure)
        except Exception as e:
            if not restore_on_failure:
                raise DojoCrashError(f"An error occurred during tactic execution: {repr(e)}")
            if isinstance(e, DojoCrashError):
                raise
            if self.proc and isinstance(self.proc, pexpect.spawn):
                kill_descendants(self.proc.pid)
                self.proc = None
            self._restore_iter_env()
            return LeanError(self.next_invalid_tr_id, f"An error occurred during tactic execution: {repr(e)}")

    def _run_tac(
        self, 
        id: int, 
        tactic: str,
        restore_on_failure: bool = True
    ) -> Optional[TacticResult]:
        if restore_on_failure:
            self._restore_iter_ctx(id)
        sid = self.id2sid[id]
        req = json.dumps({"sid": sid, "cmd": tactic}, ensure_ascii=False)
        res = self._submit_request(req)

        if res["error"] is not None:
            new_id = self.next_invalid_tr_id
            self.in_edge[new_id] = (id, tactic)
            if "proof contains `sorry`" in res["error"]:
                self.id2tr[new_id] = ProofGivenUp(new_id)
            else:
                self.id2tr[new_id] = LeanError(self.next_invalid_tr_id, res["error"])
        else:
            new_id = self.next_normal_tr_id
            self.in_edge[new_id] = (id, tactic)
            self.id2sid[new_id] = res["sid"]
            if res["tacticState"] == "no goals":
                self.id2tr[new_id] = ProofFinished(new_id, res["message"])
            else:
                self.id2tr[new_id] = TacticState(
                    pp=self._post_process(res["tacticState"]),
                    id=new_id,
                    message=res["message"],
                )
            
        return self.id2tr[new_id]
    
    def _restore_iter_ctx(self, id: int) -> None:
        if id in self.id2sid:
            return
        
        restore_path = []
        cur_id = id
        next_id = {}
        while self.in_edge[cur_id] is not None: # not the init_state
            prev_id, tactic = self.in_edge[cur_id]
            next_id[prev_id] = cur_id
            restore_path.append((prev_id, tactic))
            if prev_id in self.id2sid:
                break
            cur_id = prev_id
        
        restore_path.reverse()
        self.debug_id2pp = {}

        try:
            for prev_id, tactic in restore_path:
                cur_id = next_id[prev_id]
                req = json.dumps({"sid": self.id2sid[prev_id], "cmd": tactic}, ensure_ascii=False)
                res = self._submit_request(req)
                assert res["error"] is None, f"Error occurred during apply tactic '{tactic}' on state {prev_id}(pp='{self.id2tr[prev_id].pp}'): {res['error']}"
                # self.id2tr[cur_id].pp = self._post_process(res["tacticState"])
                # self.id2tr[cur_id].message = res["message"]
                self.debug_id2pp[cur_id] = self._post_process(res["tacticState"])
                # if self.debug_id2pp[cur_id] != self.id2tr[cur_id].pp:
                #     raise DojoCrashError(f"Mismatch in proof state during restoration for id {cur_id}")
                self.id2sid[cur_id] = res["sid"]
        except Exception as e:
            # print(f"====== RESTORE PATH FOR {id} (failed when restoring id {cur_id}) ======")
            # for prev_id, tactic in restore_path:
            #     cur_id = next_id[prev_id]
            #     print(f"prev_id: {prev_id}\n")
            #     print(f"prev_pp:\n{self.id2tr[prev_id].pp}\n")
            #     print(f"tactic:\n{tactic}\n")
            #     print(f"cur_id: {cur_id}\n")
            #     print(f"expected cur_pp:\n{self.id2tr[cur_id].pp}\n")
            #     print(f"actual cur_pp:\n{self.debug_id2pp.get(cur_id, 'N/A')}\n")
            #     print("------------------------------")
            raise DojoCrashError(f"Failed to restore {id}(pp='{self.id2tr[id].pp}')'s interactive context: {repr(e)}")

    def _restore_iter_env(self) -> None:
        self.id2sid.clear()

        try:
            self._spawn_lean_pexpect()
        except Exception as e:
            raise DojoCrashError(f"Failed to restore interactive environment: {repr(e)}")
    
    @property
    def init_state(self) -> TacticState:
        return self.id2tr.get(0, None)

    @property
    def next_normal_tr_id(self) -> int:
        self.normal_tr_cnt += 1
        return self.normal_tr_cnt

    @property
    def next_invalid_tr_id(self) -> int:
        self.invalid_result_cnt += 1
        return -(self.invalid_result_cnt)

    def __del__(self) -> None:
        try:
            if self.proc:
                kill_descendants(self.proc.pid)
                
            if self.modified_file:
                path = Path(self.modified_file.name)
                self.modified_file.close()
                if path.exists():
                    path.unlink()

        finally:
            self.proc = None
            self.modified_file = None