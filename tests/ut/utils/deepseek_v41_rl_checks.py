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
"""CPU checks for the three opt-in GRPO launches and their evidence gates."""

from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from hyper_rl.algorithm import build_algorithm
from hyper_rl.config.limits import resolve_vllm_automatic_limits
from hyper_rl.config.resolve import build_runtime_config
from hyper_rl.config.validate import validate_config
from tests.st import deepseek_v41_rl as rl
from tests.st import _deepseek_v41_rl_worker as worker
from tests.ut.utils.deepseek_v41_ep_checks import _inputs


@pytest.mark.parametrize("name,world,ep,edp", [("single", 1, 1, 1), ("eight", 8, 4, 2), ("dual", 16, 16, 1)])
def test_matrix_recipe(tmp_path, monkeypatch, name, world, ep, edp):
    """Validate each exact recipe using the production training, model and rollout checks."""
    _inputs(tmp_path)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: SimpleNamespace(type="npu"))
    monkeypatch.setenv("DS_EP_CROP", str(tmp_path))
    for key, role in (("TINY_HF", "actor"), ("TINY_VLLM", "vllm")):
        folder = tmp_path / role
        monkeypatch.setenv(key, str(folder))
        if world == 1:
            cfg = rl.read_json(folder / "config.json")
            cfg.get("text_config", cfg).update(num_hidden_layers=4, n_routed_experts=4, num_experts_per_tok=2)
            rl.save_json(folder / "config.json", cfg)
    case = rl.CASES[name]
    with pytest.raises(AssertionError, match="two complete"):
        rl.make_recipe(case, 1, tmp_path, tmp_path, 18501)
    if name == "dual":
        with pytest.raises(AssertionError, match="32 training rows"):
            rl.make_recipe(case, 2, tmp_path, tmp_path, 18501)
    answer = "ansower" if name == "eight" else "answer"
    pq.write_table(pa.table({"question": ["q"] * 32, answer: ["a"] * 32}), tmp_path / "train.parquet")
    config, contract = rl.make_recipe(case, 2, tmp_path, tmp_path, 18501)
    validate_config(resolve_vllm_automatic_limits(config), build_algorithm(config["algorithm"]))
    runtime = build_runtime_config(config)
    assert runtime.accelerator.ep_size == ep
    assert runtime.fsdp_config.edp_shard_size == edp
    assert config["data"]["max_train_samples"] == 2 * world
    assert config["data"]["answer_column"] == contract["answer_column"] == answer
    assert config["train"]["max_steps"] == contract["steps"] == 2
    assert config["rollout"]["vllm"]["data_parallel_size"] == case.local
    assert config["rollout"]["vllm"]["colocated_nodes"] == case.nodes
    assert config["train"]["accelerator"]["dp_shard"] == world
    if name == "single":
        del config["rollout"]["vllm"]["colocated_nodes"]
        with pytest.raises(ValueError, match="multi-rank"):
            validate_config(resolve_vllm_automatic_limits(config), build_algorithm(config["algorithm"]))
    if name == "dual":
        config["train"]["accelerator"].update(ep=8, edp_shard=2)
        with pytest.raises(ValueError, match="global trainer EP"):
            validate_config(resolve_vllm_automatic_limits(config), build_algorithm(config["algorithm"]))


def _record(step, rank):
    metrics = {"train/global_step": step, "policy/version": step, "train/optimizer_steps": 1,
               "train/total_loss": 0, "train/learning_rate": 1e-5, "train/gradient_norm": 1,
               "train/valid_tokens": 3, "rollout/generated_tokens": 3, "training/rollout_probs_diff_valid": 1,
               "training/log_probs_valid_tokens": 3, "training/rollout_log_probs_diff_max": 0.01,
               "weight_sync/last_full_gather": 1, "weight_sync/streaming_bucket_count": 2,
               "weight_sync/streaming_acked_buckets": 2, "weight_sync/streaming_released_buckets": 2,
               "weight_sync/streaming_max_inflight_buckets": 1, "weight_sync/streaming_max_gathered_bytes": 16,
               "weight_sync/streaming_max_packed_bytes": 16}
    return {"rank": rank, "local_rank": rank % 8, "host": f"node{rank // 8}", "ep_rank": rank,
            "group": list(range(16)), "ep": 16, "edp_shard": 1, "steps": step, "sampled_version": step - 1,
            "served_version": step, "metrics": metrics,
            "traffic": {phase: {"calls": 2, "sent": [1] * 16, "received": [1] * 16}
                        for phase in ("forward", "backward")},
            "layers": {"mlp": {"experts": 24, "calls": 3, "rows": 10, "backward": 1,
                               "local_weights": {"gate_up_proj": [24, 4, 2], "down_proj": [24, 2, 2]}}}}


@pytest.mark.parametrize("fault", ["none", "same_host", "stale", "missing_update", "backward", "second_node"])
def test_dual_evidence(tmp_path: Path, fault: str):
    """Require two distinct hosts, routing every step, publication and normal exit."""
    contract = {"topology": rl.asdict(rl.CASES["dual"]), "steps": 2, "layers": 1, "experts": 384}
    for rank in range(8, 16):
        rl.save_json(tmp_path / f"rank-{rank}.json",
                     {"rank": rank, "finished": fault != "second_node" or rank != 15, "steps": 2})
    for step in (1, 2):
        ranks = [_record(step, rank) for rank in range(16)]
        if step == 2:
            if fault == "same_host":
                for item in ranks:
                    item["host"] = "node0"
            elif fault == "stale":
                ranks[15]["sampled_version"] = 0
            elif fault == "missing_update":
                ranks[8]["served_version"] = 1
            elif fault == "backward":
                for item in ranks:
                    item["layers"]["mlp"]["backward"] = 0
        rl.save_json(tmp_path / f"step-{step}.json", {"ranks": ranks})
    if fault == "none":
        result = rl.verify(tmp_path, contract, 1)
        assert result["cross_node_ep"] and result["experts_per_rank"] == 24
        assert result["nonzero_gradient"] and result["steps"] == result["policy_version"] == 2
    else:
        with pytest.raises(AssertionError, match="hosts|version|backward|completion"):
            rl.verify(tmp_path, contract, 1)


def test_two_host_archive(tmp_path):
    """Reject a missing host or differing evidence even if both individual results say PASS."""
    path = tmp_path / "dual" / "job"
    for node in range(2):
        output = path / f"run-node{node}"
        output.mkdir(parents=True)
        rl.save_json(output / "contract.json", {"case": "dual", "run_id": "job", "revision": "test",
                     "topology": rl.asdict(rl.CASES["dual"]), "steps": 2, "layers": 1, "experts": 384})
        rl.save_json(output / "result.json", {"run_id": "job", "status": "PASS", "host": f"node{node}", "node": node})
        for rank in range(node * 8, (node + 1) * 8):
            rl.save_json(output / f"rank-{rank}.json", {"rank": rank, "finished": True, "steps": 2})
        for step in (1, 2):
            rl.save_json(output / f"step-{step}.json", {"ranks": [_record(step, rank) for rank in range(16)]})
        if node == 0:
            with pytest.raises(AssertionError, match="Missing evidence"):
                rl.summarize(tmp_path, "dual", "job", False)
    assert rl.summarize(tmp_path, "dual", "job", True)["status"] == "PASS"
    rl.save_json(output / "step-2.json", {"ranks": []})
    with pytest.raises(AssertionError, match="Different reports"):
        rl.summarize(tmp_path, "dual", "job", False)


def test_step_observer(tmp_path, monkeypatch):
    """Exercise the worker on two publications and verify per-step hook counter resets."""
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(worker, "run_synchronized", lambda op, callback: callback())
    monkeypatch.setattr(worker, "_gather", lambda value: [value])
    report = _record(1, 0)
    monkeypatch.setattr(worker, "_attach", lambda *args, **kwargs: report)
    rl.save_json(tmp_path / "contract.json", {"topology": rl.asdict(rl.CASES["single"])})
    versions = iter([0, 1, 1, 2])
    log = []
    trainer = SimpleNamespace(
        rollout_engine=SimpleNamespace(generation_policy_version=lambda: next(versions)),
        rollout_manager=SimpleNamespace(generate=lambda **kw: kw["policy_version"]),
        _tracker=SimpleNamespace(log=lambda metrics, step, **kw: log.append(step)),
    )
    worker._observe_training(trainer, tmp_path, [])
    for step in (1, 2):
        assert trainer.rollout_manager.generate(policy_version=step - 1) == step - 1
        trainer._tracker.log(_record(step, 0)["metrics"], step=step, samples=[])
        item = rl.read_json(tmp_path / f"step-{step}.json")["ranks"][0]
        assert (item["sampled_version"], item["served_version"]) == (step - 1, step)
        assert item["layers"]["mlp"]["rows"] == (10 if step == 1 else 0)
    assert log == [1, 2]


@pytest.mark.parametrize("phase", ["forward", "backward"])
def test_local_traffic_insufficient(phase):
    """An EP16 group with exclusively on-host payloads must fail."""
    reports = [_record(1, rank) for rank in range(16)]
    for item in reports:
        peers = [int(i // 8 == item["rank"] // 8) for i in range(16)]
        item["traffic"][phase].update(sent=peers, received=peers)
    with pytest.raises(AssertionError, match=f"No remote {phase}"):
        rl.check_traffic(reports, cross_host=True)


def test_gradient_comparison(tmp_path):
    """Compare raw gradient values and reject truncated or nonfinite inputs."""
    from tests.st._v41_parity import _compare_tensor

    path = tmp_path / "gradient.bin"
    x = torch.tensor([3.0, 4.0])
    assert _compare_tensor(x, path, True)["norm"] == 5
    assert _compare_tensor(x, path, False)["max_abs"] == 0
    assert _compare_tensor(2 * x, path, False)["relative_l2"] == 1
    with pytest.raises(AssertionError, match="Truncated"):
        _compare_tensor(torch.ones(4), path, False)
    with pytest.raises(AssertionError, match="Nonfinite"):
        _compare_tensor(torch.tensor([float("nan")]), path, False)


@pytest.mark.parametrize("fault", ["ok", "logits", "nll", "gradients"])
def test_parity_decision(tmp_path, fault):
    """Verify that forward, loss and gradient errors independently reject a run."""
    from tests.st.deepseek_v41_ep import check_parity

    for ep in (1, 8):
        folder = tmp_path / f"ep{ep}"
        folder.mkdir()
        grad = {"relative_l2": 0.1 if fault == "gradients" else 0, "norm": 2, "max_abs": 0.2}
        rl.save_json(folder / "gradients.json", {"mlp.experts.down_proj": grad})
        for rank in range(8):
            row = _record(1, rank)
            row.update(ep=ep, ep_rank=rank % ep, group=list(range(ep)) if ep == 8 else [rank],
                       input_sha256=str(rank), tokens=2, log_probs=[-1.0], logit_shape=[1, 2, 10],
                       logits={"relative_l2": 0.2 if fault == "logits" else 0},
                       nll=1.1 if ep == 8 and fault == "nll" else 1.0)
            row["layers"]["mlp"]["rows"] = 12
            rl.save_json(folder / f"rank{rank}.json", row)
    actor = {"num_hidden_layers": 1, "n_routed_experts": 192, "num_experts_per_tok": 6}
    if fault == "ok":
        check_parity(tmp_path, actor)
        assert rl.read_json(tmp_path / "parity.json")["passed"]
    else:
        with pytest.raises(AssertionError, match="parity failed"):
            check_parity(tmp_path, actor)
