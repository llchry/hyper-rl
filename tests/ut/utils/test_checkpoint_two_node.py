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


@pytest.mark.parametrize("ep", [1, 8])
def test_grpo_resume(tmp_path, ep):
    from tests.st import _two_node_grpo as grpo
    from tests.ut.utils.resume_harness_checks import _job

    cfg = dict(train=dict(accelerator=dict(dp_shard=8, tp=1, ep=ep)), data={}, rollout={"vllm": {}})
    grpo._expand(cfg, ep)
    assert cfg["data"]["max_train_samples"] == 96
    assert cfg["train"]["accelerator"]["edp_shard"] == (1 if ep == 1 else 2)
    for name, step in (("C", 2), ("D", 4)):
        directory = tmp_path / name
        target = directory / "checkpoints" / f"step_{step}"
        target.mkdir(parents=True)
        write_event(target / "checkpoint_complete.json", dict(
            schema=suite.CHECKPOINT_SCHEMA, step=step, world_size=16, shards=list(range(16)),
            optimizer_parallel_topology=cfg["train"]["accelerator"]))
        for node in (0, 1):
            work = tmp_path / f"node{node}"
            work.mkdir(exist_ok=True)
            write_event(work / f"{name}.prepared.yaml", cfg)
        for rank in range(16):
            rec = _job(name, rank % 8)
            rec.update(dp=rank, rank=rank, expert_mesh=[ep, rank % ep, 2 if ep == 8 else 1])
            for state in (["S0"] if name == "C" else ["S1", "S2"]):
                rec[state]["model"]["layer.experts.weight"] = rank
            for row in rec["steps"]:
                row["samples"] = expected_batch(row["step"], rank, size=96, world=16)[1]
            write_event(directory / f"rank_{rank}.json", rec)
    checks = grpo.check(tmp_path, ep)
    assert checks.status == "PASS", (checks.errors, checks.missing)
    rec["S2"]["optimizer"]["step"] += 1
    write_event(tmp_path / "D/rank_15.json", rec)
    assert grpo.check(tmp_path, ep).status == "FAIL"


def test_fault_requires_rank8_and_rejection(tmp_path):
    _fixture(tmp_path)
    partial = tmp_path / "crash/checkpoints/step_3"
    partial.mkdir(parents=True)
    (tmp_path / "node1").mkdir()
    write_event(tmp_path / "node1/crash.json", dict(exit=-9, injected=True, killed_children=[999]))
    write_event(tmp_path / "crash/hit.json", dict(pid=999, rank=8, step=3))
    for rank in range(16):
        if rank != 8:
            (partial / f"rank_{rank}").mkdir()
        write_event(tmp_path / f"restore/reject_{rank}.json",
                    dict(rank=rank, path=str(partial),
                         reason=f"Checkpoint completion manifest is missing: {partial}/checkpoint_complete.json"))
    assert suite._verify_case(tmp_path, 4).status == "PASS"
    (partial / "checkpoint_complete.json").touch()
    assert suite._verify_case(tmp_path, 4).status == "FAIL"


def test_multiple_restarts(tmp_path):
    _fixture(tmp_path)
    (tmp_path / "middle").mkdir()
    for rank in range(16):
        path = tmp_path / f"save/rank_{rank}.json"
        rec = suite._read(path)
        rec["first"] = {"step": 1}
        write_event(path, rec)
        rec.update(process="middle", second=rec["prefix"][1])
        write_event(tmp_path / f"middle/rank_{rank}.json", rec)
    assert suite._verify_case(tmp_path, 5).status == "PASS"
    rec["second"]["samples"][0] += 1
    write_event(tmp_path / "middle/rank_15.json", rec)
    assert suite._verify_case(tmp_path, 5).status == "FAIL"


def test_reject_wrong_world(tmp_path):
    _fixture(tmp_path)
    (tmp_path / "reject").mkdir()
    for rank in range(8):
        path = tmp_path / f"reject/rank_{rank}.json"
        write_event(path, dict(rank=rank, path=str(tmp_path / "save/checkpoints/step_2"),
                               reason="Checkpoint world size does not match the active job: checkpoint=16, active=8"))
    assert suite._verify_case(tmp_path, 6).status == "PASS"
    write_event(path, dict(rank=7, path="", reason="OOM"))
    assert suite._verify_case(tmp_path, 6).status == "FAIL"


@pytest.mark.parametrize("case,node", [(2, 0), (3, 1), (4, 0), (4, 1), (5, 1), (6, 0), (6, 1)])
def test_phase_launch_plan(tmp_path, monkeypatch, case, node):
    args = SimpleNamespace(node_rank=node, master_addr="192.0.2.1", port=29751, timeout=10)
    mine, peer = tmp_path / f"node{node}", tmp_path / f"node{1-node}"
    mine.mkdir()
    peer.mkdir()
    calls = []

    def capture(cmd, cwd, log, timeout, details, **options):
        calls.append((cmd, options))

    monkeypatch.setattr(suite, "_wait", lambda *args: {})
    monkeypatch.setattr(suite, "supervise", capture)
    phase = suite.PHASES[case][1]
    suite._phase(args, case, tmp_path, mine, peer, 1, phase)
    if case == 6 and node == 1:
        assert not calls
        return
    (cmd, options), = calls
    assert options["peer_failure"] == peer / "failed.json"
    assert f"--node-rank={node}" in cmd
    assert "--master-port=29752" in cmd
    assert ("--nnodes=1" if case == 6 else "--nnodes=2") in cmd
    if case in (2, 3):
        assert cmd[2] == "tests.st._two_node_grpo" and cmd[4] == "D"
        assert cmd[6] == ("1" if case == 2 else "8")
    elif case == 4:
        assert options["hit"] == (tmp_path / "crash/hit.json" if node == 1 else peer / "crash.json")
    else:
        assert cmd[-2] == phase and "hit" not in options
