import re
import os
import json
import psutil
import pexpect
import tempfile
from pathlib import Path
from dataclasses import dataclass, field
from contextlib import contextmanager
from typing import Union, Tuple, List, Dict, Any, Optional, TextIO, Generator

# utility functions
@contextmanager
def working_directory(
    path: Union[Path, str] = None
) -> Generator[Path, None, None]:
    origin = Path.cwd()
    path = Path(path)
    assert path.exists()
    os.chdir(path)
    try:
        yield path
    finally:
        os.chdir(origin)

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

# dojo states
@dataclass(frozen=True)
class TacticState:
    pp: str
    id: int = field(compare=False)
    message: Optional[str] = field(default=None, compare=False)

@dataclass(frozen=True)
class ProofFinished:
    id: int
    message: Optional[str] = field(default=None, compare=False)

@dataclass(frozen=True)
class ProofGivenUp:
    id: int

@dataclass(frozen=True)
class LeanError:
    id: int
    error: str

NormalResult = Union[
    TacticState,
    ProofFinished
]

TacticResult = Union[
    TacticState,
    ProofFinished,
    LeanError,
    ProofGivenUp,
]

class Dojo:
    root_dir: Path = None
    entry: str = None
    timeout: int = 30
    DOJO_NUM_THREADS: int = 1
    DOJO_MEMORY_LIMIT: int = 32

    states: Dict[int, NormalResult] = None
    interaction_path: List[Tuple[int, str]] = None
    invalid_state_cnt: int = 0

    modified_file: TextIO = None
    proc: pexpect.spawn = None
    
    def __init__(
        self, 
        root_dir: Path, 
        entry: str, 
        timeout: int = 30,
        DOJO_NUM_THREADS: int = 1,
        DOJO_MEMORY_LIMIT: int = 32,
        tempfile_prefix: str = "tmp_thm",
    ) -> None:
        with working_directory(root_dir):
            self.root_dir = root_dir
            self.entry = entry

            if isinstance(timeout, int) and timeout > 0:
                self.timeout = timeout
            else:
                raise RuntimeError(f"DojoInitError: Invalid timeout value '{timeout}'.")
            
            if isinstance(DOJO_NUM_THREADS, int) and DOJO_NUM_THREADS > 0:
                self.DOJO_NUM_THREADS = DOJO_NUM_THREADS
            else:
                raise RuntimeError(f"DojoInitError: Invalid DOJO_NUM_THREADS value '{DOJO_NUM_THREADS}'")
            
            if isinstance(DOJO_MEMORY_LIMIT, int) and DOJO_MEMORY_LIMIT > 0:
                self.DOJO_MEMORY_LIMIT = DOJO_MEMORY_LIMIT
            else:
                raise RuntimeError(f"DojoInitError: Invalid DOJO_MEMORY_LIMIT value '{DOJO_MEMORY_LIMIT}'")
        
        self.states = dict()
        self.interaction_path = []
        self.tempfile_prefix = tempfile_prefix

    def __enter__(self) -> "Dojo":
        code = self.entry
        self._set_modified_file_by_code(code)
        self.spawn_pexpect()
        return self
    
    def _set_modified_file_by_code(self, code: str) -> None:
        os.makedirs(self.root_dir / "temp_files", exist_ok=True)
        self.modified_file = tempfile.NamedTemporaryFile(
            "wt",
            prefix=self.tempfile_prefix,
            suffix=".lean",
            dir=self.root_dir / "temp_files",
            delete=False,
        )
        self.modified_file.write(code)
        self.modified_file.flush()
        self.modified_file.close()

    def spawn_pexpect(self) -> None:
        with working_directory(self.root_dir):
            memory_limit = 1024 * self.DOJO_MEMORY_LIMIT
            modified_path = Path(self.modified_file.name).relative_to(self.root_dir)
            cmd = f"lake env lean --threads={self.DOJO_NUM_THREADS} --memory={memory_limit} {modified_path}"
            try:
                self.proc = pexpect.spawn(
                    cmd, timeout=self.timeout, encoding="utf-8", echo=False
                ) 
            except Exception as e:
                raise RuntimeError(f"DojoInitError: Failed to spawn lean process: {e}")
        
        try:
            res = json.loads(self._read_next_line()[0]) 
        except Exception as e:
            if isinstance(e, EOFError):
                raise RuntimeError(f"DojoInitError: Unexpected EOF during getting init_state: {e}")
            elif isinstance(e, pexpect.TIMEOUT):
                raise RuntimeError("DojoInitError: The current timeout setting is insufficient to compile the Lean file and obtain the initial state. Please increase the timeout duration.")
            else:
                raise 
        
        if res["error"]:
            raise RuntimeError("DojoInitError: Error occurred during getting init_state.")
        if res["tacticState"] == "no goals":
            raise RuntimeError("DojoInitError: The goal of the theorem can't be 'no goals'")
        self.states[0] = TacticState(
            self._post_process(res["tacticState"]),
            res["sid"],
        )

    def _check_alive(self) -> None:
        if self.proc.isalive():
            return
        exit_code = self.proc.exitstatus
        output = self.proc.before if hasattr(self.proc, "before") else ""
        raise EOFError(f"Process crashed (exit code: {exit_code}). Output before crash:\n{output}")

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
            except Exception:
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

    def run_tac(self, state: TacticState, tactic: str) -> TacticResult:
        try:
            return self._run_tac(state, tactic)
        except Exception as e:
            if self.proc:
                kill_descendants(self.proc.pid)
                self.proc = None
            self._restore_iter_env()
            return LeanError(self.next_invalid_state_id, f"Lean process terminated abnormally: {e}")         
    
    def _run_tac(self, state: TacticState, tactic: str) -> TacticResult:
        try:
            if self.proc is None:
                raise RuntimeError("Lean process is not running.")
            if not isinstance(state, TacticState):
                return LeanError(self.next_invalid_state_id, f"Attempting to run a tactic on an invalid state {state}.")
            if not isinstance(tactic, str):
                return LeanError(self.next_invalid_state_id, f"Invalid tactic {tactic}")
            
            tsid = state.id
            req = json.dumps({"sid": tsid, "cmd": tactic}, ensure_ascii=False)
            res = self._submit_request(req)
            
            if res["error"] is not None:
                if "proof contains `sorry`" in res["error"]:
                    return ProofGivenUp(self.next_invalid_state_id)
                else:
                    return LeanError(self.next_invalid_state_id, res["error"].strip())
            elif res["tacticState"] == "no goals":
                assert res["sid"] > self.max_state_id
                self.interaction_path.append([tsid, tactic])
                self.states[res["sid"]] = ProofFinished(res["sid"], res["message"])
                return self.states[res["sid"]]
            else:
                if res["sid"] in self.states:
                    return self.states[res["sid"]]
                assert res["sid"] > self.max_state_id
                tactic_state = TacticState(
                    self._post_process(res["tacticState"]),
                    res["sid"],
                    res["message"],
                )
                self.interaction_path.append([tsid, tactic])
                self.states[res["sid"]] = tactic_state
                return tactic_state
            
        except Exception as e:
            if isinstance(e, EOFError):
                raise RuntimeError(f"DojoCrashError: The Lean process encountered an EOF error and has been terminated: {e}")
            elif isinstance(e, pexpect.TIMEOUT):
                raise RuntimeError(f"DojoTacticTimeoutError: The Lean process remained unresponsive after {self.timeout} seconds and has been terminated.")
            else:
                raise

    def _restore_iter_env(self) -> None:
        assert self.modified_file is not None
        try:
            self.spawn_pexpect()
            for [sid, tactic] in self.interaction_path:
                req = json.dumps({"sid": sid, "cmd": tactic}, ensure_ascii=False)
                res = self._submit_request(req)
                assert res["error"] is None
        except Exception as e:
            raise RuntimeError(f"DojoCrashError: Failed to restore interactive environment: {e}")
    
    @property
    def init_state(self) -> Optional[TacticState]:
        return self.states.get(0)
    
    @property
    def max_state_id(self) -> int:
        return len(self.states) - 1

    @property
    def next_invalid_state_id(self) -> int:
        self.invalid_state_cnt += 1
        return -self.invalid_state_cnt

    def __exit__(self, exc_type: None, exc_val: None, exc_tb: None) -> None:
        """Exit Dojo.

        Args:
            exc_type (None): _description_
            exc_val (None): _description_
            exc_tb (None): _description_
        """
        if self.proc:
            kill_descendants(self.proc.pid)
            self.proc = None
        if self.modified_file:
            try:
                path = Path(self.modified_file.name)
                self.modified_file.close()
                if path.exists():
                    path.unlink()
            except Exception as e:
                pass
            finally:
                self.modified_file = None

        self.entry = None
        self.interaction_path.clear()
        self.states.clear()