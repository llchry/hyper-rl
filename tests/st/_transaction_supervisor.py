# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Linux-only supervisor for a single dedicated A3 job, including detached vLLM sessions."""
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def _children():
    path = Path(f"/proc/self/task/{os.getpid()}/children")
    return [int(pid) for pid in path.read_text().split()]


def isolate():
    """Call only in the standalone runner before it creates any jobs."""
    if sys.platform != "linux" or _children():
        raise RuntimeError("Requires a dedicated Linux supervisor with no children")
    # PR_SET_CHILD_SUBREAPER keeps detached grandchildren within our cleanup scope.
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "Cannot enable child subreaper")


def _drain():
    deadline = time.monotonic() + 30
    killed = set()
    while children := _children():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Unreaped job children: {children}")
        for pid in children:
            # Never signal a PID from a log. Only target our own unreaped children.
            if os.waitpid(pid, os.WNOHANG)[0] == 0:
                os.kill(pid, signal.SIGKILL)
                killed.add(pid)
        time.sleep(0.05)
    return sorted(killed)


def supervise(args, cwd, log, timeout, details, hit=None, *, peer_failure=None):
    """Require a live fault boundary and bound both job execution and cleanup."""
    if _children() or (hit and hit.exists()):
        raise RuntimeError("Unexpected child or stale injection evidence")
    deadline = time.monotonic() + timeout
    with log.open("wb") as stream:
        process = subprocess.Popen(args, start_new_session=True, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                if peer_failure is not None and peer_failure.exists():
                    raise RuntimeError(f"Peer node failed, see {peer_failure}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Phase exceeded {timeout}s")
                if hit and hit.is_file():
                    process.kill()
                    details["injected"] = True
                    break
                time.sleep(0.1)
        finally:
            if process.poll() is None:
                process.kill()
            details["exit"] = process.wait(timeout=10)
            details["killed_children"] = _drain()
    if hit:
        if not details.get("injected") or details["exit"] != -signal.SIGKILL:
            raise AssertionError("Launcher exited before controlled SIGKILL")
    elif details["exit"]:
        raise AssertionError(f"Unexpected launcher exit {details['exit']}")
