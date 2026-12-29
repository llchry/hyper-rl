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
"""CPU self-checks for crash boundaries, fail-closed supervision and recovery evidence."""
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.st import _transaction_probe as probe
from tests.st import _transaction_supervisor as supervisor
from tests.st import checkpoint_transactions as txn
from tests.st.resume_checks import Checks, expected_batch
from tests.ut.utils.resume_harness_checks import _job


def _commit(path, step):
    path.mkdir(parents=True, exist_ok=True)
    probe.write_event(path / txn.MARKER, dict(step=step, world_size=8, schema=txn.CHECKPOINT_SCHEMA))
    probe.write_event(path / "extra_state.json", dict(global_step=step))
    for rank in range(8):
        (path / f"rank_{rank}").mkdir(exist_ok=True)


@pytest.mark.parametrize("case", txn.CASES)
def test_fault_hook(case, tmp_path, monkeypatch):
    """Drive the real probe with a minimal checkpoint backend, including marker replacement."""
    _, step, _ = txn.CASES[case]
    root = tmp_path / "checkpoints"
    target = root / f"step_{step}"
    target.mkdir(parents=True)
    backend = SimpleNamespace(dcp_save=Mock(), os=probe.os)
    manager = SimpleNamespace(output_dir=root, load_path=None, directory=lambda i: root / f"step_{i}",
                              complete_step=Mock())
    trainer = SimpleNamespace(state=SimpleNamespace(global_step=step), checkpoints=manager)
    record = dict(job="tx-" + case, rank=0, saves=[step])

    def overwrite(state):
        (target / txn.MARKER).unlink()
        backend.dcp_save({"model": 1})

    manager.save = overwrite
    monkeypatch.setattr(probe.time, "sleep", lambda seconds: None)
    with ExitStack() as stack:
        probe.install(stack, backend, trainer, record, tmp_path, Mock())
        with pytest.raises(TimeoutError):
            if case == "first":
                (target / "model").write_bytes(b"data")
                backend.dcp_save({"model": 1})
            elif case == "fallback":
                for rank in range(1, 8):
                    (target / f"rank_{rank}").mkdir()
                backend.dcp_save({"runtime": 1})
            elif case == "overwrite":
                _commit(target, step)
                manager.complete_step(trainer.state)
            else:
                _commit(target, step)
                marker = target / txn.MARKER
                marker.rename(target / "tmp")
                backend.os.replace(target / "tmp", marker)
    hit = txn._read(tmp_path / "hit.json")
    assert txn._boundary(case, tmp_path, hit) == target
    with pytest.raises(AssertionError):
        txn._boundary(case, tmp_path, dict(hit, point="other"))
    if case == "post":
        (target / txn.MARKER).unlink()
    else:
        (target / txn.MARKER).touch()
    with pytest.raises(AssertionError):
        txn._boundary(case, tmp_path, hit)


def test_require_real_rejection(tmp_path):
    manager = SimpleNamespace(load_path=tmp_path, validate_resume=Mock())
    with pytest.raises(AssertionError):
        probe.reject(manager, tmp_path, 0)
    manager.validate_resume.side_effect = RuntimeError("NPU unavailable")
    with pytest.raises(RuntimeError):
        probe.reject(manager, tmp_path, 0)
    manager.validate_resume.side_effect = RuntimeError(
        f"Checkpoint completion manifest is missing: {tmp_path / txn.MARKER}")
    for rank in range(8):
        probe.reject(manager, tmp_path, rank)
    txn._rejected(tmp_path, tmp_path)
    (tmp_path / "reject-3.json").unlink()
    with pytest.raises(FileNotFoundError):
        txn._rejected(tmp_path, tmp_path)


@pytest.mark.parametrize("fault", ["premature", "timeout", "hit", "stale"])
def test_supervisor(fault, monkeypatch, tmp_path):
    monkeypatch.setattr(supervisor.signal, "SIGKILL", 9, raising=False)
    hit = tmp_path / "hit.json"
    process = Mock()
    process.poll.return_value = 1 if fault == "premature" else None
    process.wait.return_value = 1 if fault == "premature" else -9

    def launch(*args, **kwargs):
        if fault == "hit":
            hit.touch()
        return process

    monkeypatch.setattr(supervisor, "_children", lambda: [])
    monkeypatch.setattr(supervisor.subprocess, "Popen", launch)
    details = {}
    if fault == "stale":
        hit.touch()
    args = ([], tmp_path, tmp_path / "log", 0 if fault == "timeout" else 60, details, hit)
    if fault == "hit":
        supervisor.supervise(*args)
        assert details["injected"] and details["exit"] == -9
    else:
        with pytest.raises({"premature": AssertionError, "timeout": TimeoutError, "stale": RuntimeError}[fault]):
            supervisor.supervise(*args)
        assert not details.get("injected")
    if fault == "timeout":
        process.kill.assert_called_once()


def test_cleanup_adopted_only(monkeypatch):
    children = Mock(side_effect=[[12, 14], [19], []])
    kill = Mock()
    monkeypatch.setattr(supervisor, "_children", children)
    monkeypatch.setattr(supervisor.os, "waitpid", lambda pid, flags: (pid if pid == 14 else 0, 0))
    monkeypatch.setattr(supervisor.os, "WNOHANG", 1, raising=False)
    monkeypatch.setattr(supervisor.signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(supervisor.os, "kill", kill)
    assert supervisor._drain() == [12, 19]
    assert [args[0] for args, _ in kill.call_args_list] == [12, 19]


@pytest.mark.parametrize("start,fault", [(2, ""), (4, ""), (4, "rng"), (2, "data"), (2, "iterator"), (4, "skip")])
def test_restored(tmp_path, start, fault):
    for step in range(start + 2, 11, 2):
        _commit(tmp_path / "checkpoints" / f"step_{step}", step)
    for rank in range(8):
        rec = _job("B", rank)
        trace = rec["cpu_trace"][:8]
        for item in trace:
            item["step"] = start
        rec.update(job="tx-restore", max_steps=10, publication=[start, True], cpu_trace=trace,
                   saves=list(range(start + 2, 11, 2)))
        rec["S1"]["progress"]["global_step"] = rec["S2"]["progress"]["global_step"] = start
        probe.write_event(tmp_path / f"saved-{rank}.json", dict(rank=rank, dp=rank, step=start,
                          lr=[start + 1], state=rec["S1"], fp32=rec["fp32"]))
        template = rec["steps"][0]
        rec["steps"] = []
        for step in range(start + 1, 11):
            epoch, samples = expected_batch(step, rank)
            rec["steps"].append(dict(template, step=step, samples=samples, epoch=epoch, requested=step - 1,
                                     admitted=step - 1, served=[step - 1], published=step,
                                     lr=[[step]], after_lr=[step + 1]))
            if step > start + 1:
                if (step - 1) % 3 == 0:
                    trace.extend(dict(event=e, step=step - 1, sha256="cpu") for e in ("iter.before", "iter.after"))
                trace.append(dict(event="generate.before", step=step - 1))
        rec["adam"] = [dict(status="advanced") for _ in rec["steps"]]
        if rank == 5:
            if fault == "rng":
                rec["S2"]["cpu_rng"][0] += 1
            if fault == "data":
                rec["steps"][0]["samples"][0] += 1
            if fault == "iterator":
                trace[4]["sha256"] = "shifted"
            if fault == "skip":
                rec["steps"].pop(0)
        probe.write_event(tmp_path / f"rank_{rank}.json", rec)
    checks = Checks()
    txn._restored(checks, tmp_path, tmp_path, start)
    assert checks.status == ("FAIL" if fault else "PASS"), (checks.errors, checks.missing)


@pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux child subreaper")
def test_linux_detached_child(tmp_path):
    """Keep subreaper scope out of pytest and bound the dummy processes even on failure."""
    worker = tmp_path / "worker.py"
    worker.write_text("""import os, time
from pathlib import Path
Path("pid").write_text(str(os.getpid()))
Path("hit").touch()
time.sleep(15)
""", encoding="utf-8")
    launcher = tmp_path / "launcher.py"
    launcher.write_text("""import subprocess, sys
subprocess.run([sys.executable, "worker.py"], start_new_session=True, check=True)
""", encoding="utf-8")
    script = """import sys
from pathlib import Path
from tests.st._transaction_supervisor import isolate, supervise, _children
root = Path(sys.argv[1])
isolate()
details = {}
supervise([sys.executable, "launcher.py"], root, root / "log", 8, details, root / "hit")
assert int((root / "pid").read_text()) in details["killed_children"]
assert not _children()
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], cwd=Path(__file__).resolve().parents[3],
                   check=True, timeout=25)
