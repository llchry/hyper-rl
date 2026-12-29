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
"""CPU self-checks for MN-001 orchestration and 16-rank evidence."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from tests.st import checkpoint_two_node as suite
from tests.st._transaction_probe import write_event
from tests.st.resume_checks import expected_batch


def _fixture(root):
    directory = root / "save/checkpoints/step_2"
    directory.mkdir(parents=True)
    (root / "restore").mkdir()
    shards = []
    for rank in range(16):
        (directory / f"rank_{rank}").mkdir()
        shards.append(dict(rank=rank, sampler=dict(dp_rank=rank, dp_size=16)))
        steps = []
        for step in range(1, 4):
            batches = [expected_batch(step, i, size=96, world=16)[1] for i in range(16)]
            steps.append(dict(samples=batches[rank], cpu="c", npu="n", total=sum(map(sum, batches))))
        start = dict(progress=dict(global_step=2), model=dict(sha256=str(rank)), optimizer=[2],
                     scheduler=[2], lr=0.1, rng=dict(cpu="cpu", npu="npu"), loader=[2], adam_step=2, active=True)
        end = dict(start, progress=dict(global_step=3), model=dict(sha256=f"end{rank}"), optimizer=[3],
                   adam_step=3, lr=0.08)
        for phase in ("save", "restore"):
            rec = dict(rank=rank, local=rank % 8, node=rank // 8, phase=phase, process=phase,
                       versions={"torch": "test"}, initial_model={}, initial_rng=dict(cpu="x", npu="y"),
                       boundary=start, final=end, prefix=steps[:2], next=steps[2])
            write_event(root / phase / f"rank_{rank}.json", rec)
    write_event(directory / "checkpoint_complete.json",
                dict(schema=suite.CHECKPOINT_SCHEMA, step=2, world_size=16, shards=shards))


@pytest.mark.parametrize("fault", ["none", "rank", "model", "optimizer", "rng", "next", "final", "missing"])
def test_cross_host_evidence(tmp_path, fault):
    _fixture(tmp_path)
    file = tmp_path / "restore/rank_14.json"
    rec = suite._read(file)
    if fault == "missing":
        file.unlink()
        with pytest.raises(FileNotFoundError):
            suite._check(tmp_path)
        return
    if fault == "rank":
        rec["node"] = 0
    if fault in ("model", "optimizer", "rng"):
        rec["boundary"][fault] = {"invalid": True}
    if fault == "next":
        rec["next"]["samples"][0] += 1
    if fault == "final":
        rec["final"]["adam_step"] = 2
    write_event(file, rec)
    assert suite._check(tmp_path).status == ("PASS" if fault == "none" else "FAIL")


def test_host_identity():
    info = dict(boot="a", settings={"commit": "one"})
    with pytest.raises(ValueError):
        suite._validate_pair(info, info)
    other = deepcopy(info)
    other["boot"] = "b"
    suite._validate_pair(info, other)
    other["settings"]["commit"] = "two"
    with pytest.raises(ValueError):
        suite._validate_pair(info, other)


def test_peer_failure(tmp_path):
    failure = tmp_path / "failed.json"
    write_event(failure, {})
    with pytest.raises(RuntimeError, match="Peer failed"):
        suite._wait(tmp_path / "not-ready", failure, 30)


def test_two_launch_commands(tmp_path, monkeypatch):
    mine, peer = tmp_path / "node0", tmp_path / "node1"
    mine.mkdir()
    peer.mkdir()
    args = SimpleNamespace(node_rank=0, master_addr="192.0.2.1", port=29751, timeout=10)
    commands = []

    def wait(path, failure, timeout):
        if path.name == "ready.json":
            local = suite._read(mine / path.name)
            return dict(local, boot="another host", nonce="other")
        if path.name == "ack.json":
            return suite._read(mine / "ready.json")["nonce"]
        return {} if path.parent == peer else suite._read(path)

    def launch(cmd, cwd, log, timeout, details, *, peer_failure):
        assert peer_failure == peer / "failed.json"
        commands.append(cmd)
        details["exit"] = 0

    _fixture(tmp_path)
    monkeypatch.setattr(suite, "_wait", wait)
    monkeypatch.setattr(suite, "supervise", launch)
    monkeypatch.setattr(suite, "_boot_id", lambda: "host0")
    monkeypatch.setattr(suite.subprocess, "check_output", lambda *a, **kw: "commit")
    suite._coordinate(args, tmp_path, mine, peer)
    assert [cmd[-2] for cmd in commands] == ["save", "restore"]
    for index, cmd in enumerate(commands):
        assert "--nnodes=2" in cmd and "--nproc-per-node=8" in cmd
        assert f"--master-port={29751 + index}" in cmd
    assert suite._read(tmp_path / "result.json")["status"] == "PASS"
