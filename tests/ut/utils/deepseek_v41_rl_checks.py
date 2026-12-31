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
import shutil
import sys
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from safetensors.torch import load_file, save_file

from hyper_rl.algorithm import build_algorithm
from hyper_rl.config.limits import resolve_vllm_automatic_limits
from hyper_rl.config.resolve import build_runtime_config
from hyper_rl.config.validate import validate_config
from tests.st import deepseek_v41_rl as rl
from tests.st import test_deepseek_v41_rl as launcher
from tests.st import _deepseek_v41_rl_worker as worker
from tests.st import _deepseek_v41_crop as crop
from tests.ut.utils.deepseek_v41_ep_checks import _expected_plan, _inputs


def _compact_pair(root, profile, monkeypatch):
    """Exercise the real shard writer with small tensors and a minimal config builder."""
    layers, experts = crop.PROFILES[profile]
    text = rl.read_json(root / "config.json")["text_config"]
    text.update(hidden_size=8, engram_layer_ids=[1], engram_num_embeddings=[3], compress_ratios=[0, 0] + [2] * 38,
                kv_source_layer_ids=[2], index_source_layer_ids=[2], candidate_source_layer_id=20,
                candidate_topk_blocks=2048)
    original = {"text_config": text, "architectures": [rl.ARCH], "model_type": "deepseek_v41"}
    original["vision_config"] = {"num_hidden_layers": 32, "hidden_size": 1024}
    rl.save_json(root / "config.json", original)
    (root / "tokenizer.json").write_text("{}")
    tensors = {key: torch.ones(2) for key in ("embed.weight", "norm.weight", "head.weight",
                                             "layers.1.engram.embed.weight")}
    for i in range(layers):
        prefix = f"layers.{i}.ffn."
        tensors[prefix + "gate.weight"] = torch.arange(384.0)[:, None].repeat(1, 8)
        tensors[prefix + "gate.bias"] = torch.arange(384.0)
        tensors[prefix + "gate.bias_vl"] = torch.arange(384.0)
        for j in range(experts + 1):
            for p in (1, 2, 3):
                tensors[prefix + f"experts.{j}.w{p}.weight"] = torch.full((2, 2), float(j))
    save_file(tensors, str(root / "source.safetensors"))
    rl.save_json(root / crop.INDEX, {"weight_map": dict.fromkeys(tensors, "source.safetensors")})

    def build(model, actor, **kwargs):
        actor.mkdir()
        config = dict(model["text_config"], num_hidden_layers=kwargs["text_layers"], architectures=[rl.ARCH],
                      model_type="deepseek_v4", compress_ratios=model["text_config"]["compress_ratios"][:layers])
        rl.save_json(actor / "config.json", config)

    target = root / profile
    with monkeypatch.context() as patch:
        patch.setattr(crop, "build_layer_cropped_config", build)
        patch.setattr(Path, "symlink_to", lambda self, dest: shutil.copyfile(dest, self))
        crop._compact(root, target, original, profile)
    for role in ("actor", "vllm"):
        state = load_file(str(next((target / role).glob("*.safetensors"))))
        assert not any(".engram." in name for name in state)
        for i in range(layers):
            gate = f"layers.{i}.ffn.gate."
            for key in ("weight", "bias"):
                torch.testing.assert_close(state[gate + key], tensors[gate + key][:experts])
    return target


@pytest.mark.parametrize("name", ["single", "eight", "dual", "deep"])
@pytest.mark.parametrize("override,expected", [(None, 3), ("2", 2), ("5", 5)])
def test_grpo_steps(tmp_path, monkeypatch, name, override, expected):
    """Run the pytest command through the CLI parser without launching training."""
    monkeypatch.setenv("DS_RL_CASE", name)
    monkeypatch.setenv("DS_RL_NODE_RANK", "0")
    monkeypatch.setenv("DS_RL_MASTER_ADDR", "localhost")
    monkeypatch.setenv("DS_RL_RUN_ID", "steps")
    monkeypatch.setenv("RL_ST_RESULT_ROOT", str(tmp_path))
    monkeypatch.delenv("DS_RL_STEPS", raising=False)
    if override is not None:
        monkeypatch.setenv("DS_RL_STEPS", override)
    commands = []
    with monkeypatch.context() as patch:
        patch.setattr(launcher.subprocess, "run", lambda cmd, **kw: commands.append(cmd))
        launcher._run(name)
    command, = commands
    if override is None:
        assert "--steps" not in command
    monkeypatch.setattr(sys, "argv", command[1:])
    steps = []
    monkeypatch.setattr(rl, "_run", lambda args, *unused: steps.append(args.steps) or {})
    rl.main()
    assert steps == [expected]


@pytest.mark.parametrize("name,world,ep,edp", [
    ("single", 1, 1, 1), ("eight", 8, 4, 2), ("dual", 16, 16, 1), ("deep", 8, 8, 1),
])
def test_matrix_recipe(tmp_path, monkeypatch, name, world, ep, edp):
    """Validate each exact recipe using the production training, model and rollout checks."""
    _inputs(tmp_path)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: SimpleNamespace(type="npu"))
    monkeypatch.delenv("ENGRAM_ASSETS", raising=False)
    if world > 1:
        profile = "4l8e" if name == "deep" else "3l16e"
        monkeypatch.setenv("DS_EP_CROP", str(_compact_pair(tmp_path, profile, monkeypatch)))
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
        with pytest.raises(AssertionError, match="48 training rows"):
            rl.make_recipe(case, 3, tmp_path, tmp_path, 18501)
    answer = "ansower" if name == "eight" else "answer"
    pq.write_table(pa.table({"question": ["q"] * 48, answer: ["a"] * 48}), tmp_path / "train.parquet")
    config, contract = rl.make_recipe(case, 3, tmp_path, tmp_path, 18501)
    matches = [rule["match"] for rule in config["train"]["plan_overrides"]]
    expected = [r for r in _expected_plan() if world == 1 or r["match"] != "model.layers.*.engram"]
    assert config["train"]["plan_overrides"] == expected
    assert "*.mlp.forward" in matches
    validate_config(resolve_vllm_automatic_limits(config), build_algorithm(config["algorithm"]))
    runtime = build_runtime_config(config)
    assert runtime.accelerator.ep_size == ep
    if world > 1:
        assert (contract["layers"], contract["experts"]) == crop.PROFILES[profile]
        assert 0 < contract["weight_bytes"] <= crop.MAX_BYTES
    assert runtime.fsdp_config.edp_shard_size == edp
    assert config["data"]["max_train_samples"] == 3 * world
    assert config["data"]["answer_column"] == contract["answer_column"] == answer
    assert config["train"]["max_steps"] == contract["steps"] == 3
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


def test_export_budget(tmp_path, monkeypatch):
    """Stop an oversize conversion before writing a success manifest."""
    _inputs(tmp_path)
    monkeypatch.setattr(crop, "MAX_BYTES", 64)
    with pytest.raises(ValueError, match="exceeds"):
        _compact_pair(tmp_path, "2l16e", monkeypatch)
    assert not (tmp_path / "2l16e/crop.json").exists()


@pytest.mark.parametrize("profile", ["3l16e", "4l8e"])
def test_indexer_repair(tmp_path, monkeypatch, profile):
    """Preserve Ascend mode 3 for early indexers and repair only known broken crops."""
    from tests.st.deepseek_v41_ep import repair_rollout

    _inputs(tmp_path)
    root = _compact_pair(tmp_path, profile, monkeypatch)
    path = root / "vllm/config.json"
    actor = (root / "actor/config.json").read_bytes()
    expected = rl.read_json(path)
    text = expected["text_config"]
    assert max(text["index_source_layer_ids"]) < text["candidate_source_layer_id"] == 20
    assert text["candidate_topk_blocks"] == 2048
    for boundary, blocks in [(-1, 2048), (20, 63), (20, 2112), (-1, 0)]:
        broken = dict(text, candidate_source_layer_id=boundary, candidate_topk_blocks=blocks)
        rl.save_json(path, dict(expected, text_config=broken))
        with pytest.raises(AssertionError, match="repair-indexer"):
            rl.preflight(root, tmp_path, 8, rollout=True)
        if blocks:
            with pytest.raises(AssertionError, match="candidate_topk_blocks"):
                repair_rollout(root)
    repair_rollout(root, indexer_only=True)
    repair_rollout(root)
    assert rl.read_json(path) == expected
    assert (root / "actor/config.json").read_bytes() == actor
    rl.preflight(root, tmp_path, 8, rollout=True)


@pytest.mark.parametrize("profile", ["3l16e", "4l8e"])
def test_text_only_rollout(tmp_path, monkeypatch, profile):
    """A text-only worker must never allocate an unpublished vision router bias."""
    from tests.st.deepseek_v41_ep import repair_rollout

    _inputs(tmp_path)
    root = _compact_pair(tmp_path, profile, monkeypatch)
    path = root / "vllm/config.json"
    expected = rl.read_json(path)
    assert expected["vision_config"] == {"num_hidden_layers": 0, "hidden_size": 1024}
    source = rl.read_json(tmp_path / "config.json")
    assert source["vision_config"]["num_hidden_layers"] == 32
    weights = rl.read_json(root / "vllm" / crop.INDEX)["weight_map"]
    assert not any(name.endswith(".bias_vl") for name in weights)
    assert "layers.0.ffn.gate.bias" in weights
    rl.save_json(path, dict(expected, vision_config=source["vision_config"]))
    repair_rollout(root, indexer_only=True)
    with pytest.raises(AssertionError, match="repair-rollout"):
        rl.preflight(root, tmp_path, 8, rollout=True)
    repair_rollout(root)
    repair_rollout(root)
    assert rl.read_json(path) == expected
    rl.preflight(root, tmp_path, 8, rollout=True)


def test_swa_only_crop(tmp_path, monkeypatch):
    """Two SWA layers work for parity but cannot initialize the Ascend V4.1 cache."""
    _inputs(tmp_path)
    root = _compact_pair(tmp_path, "2l16e", monkeypatch)
    rl.preflight(root, tmp_path, 8, rollout=False, profile="2l16e")
    with pytest.raises(AssertionError, match="compressed KV"):
        rl.preflight(root, tmp_path, 8, rollout=True)
    with pytest.raises(AssertionError, match="Expected 3l16e"):
        rl.preflight(root, tmp_path, 4, rollout=True, profile="3l16e")


@pytest.mark.parametrize("backend,kind", [("undefined", "Padded"), ("hccl", "Uneven")])
def test_exchange_probe(monkeypatch, backend, kind):
    """Exercise HP autograd in both eager paths with a simulated two-peer transport."""
    from hyper_parallel.distributed.expert_parallel.collectives import ep_all_to_all
    from tests.st._v41_collectives import ExchangeProbe, reset_traffic

    group = object()
    report = {"ep": 2, "group": [0, 1]}
    dist = torch.distributed
    monkeypatch.setattr(dist, "get_backend", lambda group: backend)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda g: [0, 1] if g is group else [0, 2])
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "all_to_all_single", lambda out, x, group: out.fill_(1))
    monkeypatch.setattr(dist, "all_to_all", lambda out, x, group: [t.fill_(1) for t in out])
    probe = ExchangeProbe(report)
    try:
        x = torch.ones(3, 2, requires_grad=True)
        ep_all_to_all(x.long(), [1, 2], [1, 1], group)
        ep_all_to_all(x, [1, 2], [1, 1], object())
        assert report["traffic"]["forward"]["calls"] == 0
        ep_all_to_all(x, [1, 2], [1, 1], group).sum().backward()
        for phase, sent, received in [("forward", [1, 2], [1, 1]), ("backward", [1, 1], [1, 2])]:
            row = report["traffic"][phase]
            assert (row["calls"], row["sent"], row["received"]) == (1, sent, received)
            assert next(iter(row["paths"])).endswith(kind)
        reset_traffic(report)
        assert all(not row["calls"] and not row["paths"] for row in report["traffic"].values())
    finally:
        probe.remove()
    ep_all_to_all(x, [1, 2], [1, 1], group)
    assert report["traffic"]["forward"]["calls"] == 0


def test_compact_guards(tmp_path, monkeypatch):
    """Reject the wrong crop and oversize checkpoints even for parity-only runs."""
    _inputs(tmp_path)
    root = _compact_pair(tmp_path, "4l8e", monkeypatch)
    with pytest.raises(AssertionError, match="Expected 2l16e"):
        rl.preflight(root, tmp_path, 8, rollout=False, profile="2l16e")
    manifest = rl.read_json(root / "crop.json")
    rl.save_json(root / "crop.json", dict(manifest, weight_bytes=crop.MAX_BYTES + 1))
    with pytest.raises(AssertionError, match="8 GB"):
        rl.preflight(root, tmp_path, 8, rollout=False, profile="4l8e")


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
            "layers": {key: {"experts": 1, "calls": 3, "rows": 10, "backward": 1,
                             "local_weights": {"gate_up_proj": [1, 4, 2], "down_proj": [1, 2, 2]}}
                       for key in ("mlp", "mlp2")}}


@pytest.mark.parametrize("fault", ["none", "same_host", "stale", "missing_update", "backward", "second_node"])
def test_dual_evidence(tmp_path: Path, fault: str):
    """Require two distinct hosts, routing every step, publication and normal exit."""
    contract = {"topology": rl.asdict(rl.CASES["dual"]), "steps": 3, "layers": 2, "experts": 16}
    for rank in range(8, 16):
        rl.save_json(tmp_path / f"rank-{rank}.json",
                     {"rank": rank, "finished": fault != "second_node" or rank != 15, "steps": 3})
    for step in (1, 2, 3):
        ranks = [_record(step, rank) for rank in range(16)]
        if step == 3:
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
        assert result["cross_node_ep"] and result["experts_per_rank"] == 1
        assert result["nonzero_gradient"] and result["steps"] == result["policy_version"] == 3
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
                     "topology": rl.asdict(rl.CASES["dual"]), "steps": 2, "layers": 2, "experts": 16})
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


@pytest.mark.parametrize("recompute", [False, True])
def test_parity_first_pass_routes(recompute):
    """Count only the original dispatch, even when backward replays an expert."""
    from torch.utils.checkpoint import checkpoint
    from tests.st._deepseek_v41_ep_worker import _observe
    from tests.st._v41_parity import _backward_with_route_counts

    stats = {"calls": 0, "rows": 0, "backward": 0}
    expert = torch.nn.Linear(2, 2, bias=False)
    x = torch.ones(594, 2, requires_grad=True)

    def block(inputs):
        return expert(inputs).sin()

    with expert.register_forward_hook(_observe(stats)):
        output = checkpoint(block, x, use_reentrant=False) if recompute else block(x)
        _backward_with_route_counts(output.sum(), {"layers": {"mlp": stats}})
    assert stats["rows"] * 8 == 4752
    assert stats["calls"] == stats["backward"] == 1
    assert stats["recompute_calls"] == int(recompute)
    assert stats["recompute_rows"] == (594 if recompute else 0)
    assert x.grad is not None and expert.weight.grad is not None


def test_parity_flash_profile(tmp_path, monkeypatch):
    """TC04 consumes the same three-layer actor as TC02 without starting vLLM."""
    from tests.st.test_deepseek_v41_ep import _setup

    _inputs(tmp_path)
    root = _compact_pair(tmp_path, "3l16e", monkeypatch)
    for key, value in {"DS_EP_CROP": root, "RL_ST_DATA": tmp_path, "RL_ST_RESULT_ROOT": tmp_path,
                       "DS_EP": 8, "DS_EP_PARITY": 1, "RL_ST_DEVICES": "0,1,2,3,4,5,6,7"}.items():
        monkeypatch.setenv(key, str(value))
    _, _, ep, actor, _ = _setup(monkeypatch, rollout=False)
    assert (ep, actor["num_hidden_layers"], actor["n_routed_experts"]) == (8, 3, 16)
    manifest = rl.read_json(root / "crop.json")
    rl.save_json(root / "crop.json", dict(manifest, profile="2l16e"))
    with pytest.raises(AssertionError, match="Expected 3l16e"):
        _setup(monkeypatch, rollout=False)


def test_parity_gradient_sources(tmp_path, monkeypatch):
    """Use synchronized FP32 main gradients, with a regular gradient fallback."""
    from tests.st import _v41_parity as parity

    model = torch.nn.Linear(2, 1)
    model.bias.grad = torch.ones_like(model.bias)
    model.bias.main_grad = None
    sync = []

    def finish():
        sync.append(True)
        model.weight.main_grad = torch.tensor([[3., 4.]])

    monkeypatch.setattr(parity, "hsdp_sync_stream", finish)
    monkeypatch.setattr(parity.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(parity.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(parity.dist, "all_gather_object", lambda out, data: out.__setitem__(0, data))
    monkeypatch.setattr(parity, "run_synchronized", lambda label, func: func())
    for degree in (1, 8):
        folder = tmp_path / f"ep{degree}"
        folder.mkdir()
        if degree == 8:
            model.weight.grad = torch.zeros_like(model.weight)
        parity._gradients(model, folder, degree == 1)
        assert rl.read_json(folder / "gradient_sources.json") == {"weight": "main_grad", "bias": "grad"}
        result = rl.read_json(folder / "gradients.json")
        assert result["weight"]["norm"] == 5 and result["weight"]["relative_l2"] == 0
        assert result["bias"]["norm"] == 1
    assert len(sync) == 2
    with pytest.raises(AssertionError, match="No main_grad or grad"):
        parity._gradients(torch.nn.Linear(2, 1), folder, False)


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


def test_moe_trace(tmp_path):
    """Ignore top-k permutations but locate a changed expert set at a specific token."""
    from contextlib import ExitStack
    from tests.st._v41_parity import _moe_deltas, _trace_moe

    class Gate(torch.nn.Module):
        def forward(self, x):
            return x, x[:, :2], torch.tensor([[2, 1], [0, 2]])

    class Block(torch.nn.Module):
        def forward(self, x):
            return self.gate(x)[0] + self.shared_experts(x)

    model = torch.nn.Module()
    model.mlp = Block()
    model.mlp.gate = Gate()
    model.mlp.shared_experts = torch.nn.Identity()
    (tmp_path / "ep1").mkdir()
    with ExitStack() as stack:
        traces = _trace_moe(model, stack)
        model.mlp(torch.arange(6.).view(2, 3))
    _moe_deltas(traces, tmp_path / "ep1", 0, True)
    layer = traces["mlp"]
    for key in ("ids", "weights"):
        layer[key] = layer[key].flip(-1)
    row = _moe_deltas(traces, tmp_path / "ep8", 0, False)["mlp"]
    assert row["changed_tokens"] == 0 and row["weights"]["relative_l2"] == 0
    layer["ids"][1, 0] = 1
    row = _moe_deltas(traces, tmp_path / "ep8", 0, False)["mlp"]
    assert row["changed_tokens"] == row["first_changed"] == 1


@pytest.mark.parametrize("fault", ["ok", "logits", "nll", "gradients", "duplicate_routes", "log_probs"])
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
            row["layers"]["mlp3"] = dict(row["layers"]["mlp"])
            if fault == "log_probs" and rank == 5 and ep == 8:
                row["log_probs"] = [-1.5914764404296875]
            for stats in row["layers"].values():
                stats.update(rows=24 if fault == "duplicate_routes" else 12, experts=2,
                             local_weights={"gate_up_proj": [2, 4, 2], "down_proj": [2, 2, 2]})
            rl.save_json(folder / f"rank{rank}.json", row)
    actor = {"num_hidden_layers": 3, "n_routed_experts": 16, "num_experts_per_tok": 6}
    if fault == "ok":
        check_parity(tmp_path, actor)
        assert rl.read_json(tmp_path / "parity.json")["passed"]
    else:
        message = "expected 96 routes" if fault == "duplicate_routes" else "parity failed"
        with pytest.raises(AssertionError, match=message):
            check_parity(tmp_path, actor)
        if fault == "log_probs":
            result = rl.read_json(tmp_path / "parity.json")
            assert not result["passed"] and result["forward"]["over_atol"] == 1
            assert result["forward"]["ranks"][5]["worst_index"] == 0
            assert result["gradient_tensors"] == 1 and result["max_nll_delta"] == 0


def test_native_flash_launch(tmp_path, monkeypatch):
    """Native TC05 must keep the EP method and bypass private vLLM patches."""
    from examples.gsm8k.scripts import deepseek_v41_runtime as runtime

    _inputs(tmp_path)
    root = _compact_pair(tmp_path, "4l8e", monkeypatch)
    rl.save_json(root / "actor/engram_assets.json", {"layer_ids": [], "num_embeddings": []})
    monkeypatch.setenv("DS_EP_CROP", str(root))
    monkeypatch.setenv("DEEPSEEK_V41_RUNTIME", "native")
    monkeypatch.setenv("EP", "8")
    monkeypatch.setenv("EDP_SHARD", "1")
    for key in ("ENGRAM_ASSETS", "HF_MODEL", "VLLM_MODEL", "TRAIN_DATA"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(runtime, "_plugin_metadata", lambda *_: None)
    monkeypatch.setattr(runtime.deepseek_v41_compat, "stage_compat", lambda *_: pytest.fail("compat called"))
    monkeypatch.setattr(Path, "symlink_to", lambda self, dest, **kwargs: shutil.copyfile(dest, self))
    pq.write_table(pa.table({"question": ["q"] * 24, "answer": ["a"] * 24}), tmp_path / "train.parquet")
    config, _ = rl.make_recipe(rl.CASES["deep"], 3, tmp_path, tmp_path, 18501)
    runtime.prepare(tmp_path, config)
    train = runtime.load_config(str(tmp_path / "launch.yaml"), [])["train"]
    assert train["accelerator"]["ep"] == 8
    assert train["plan_overrides"] == [r for r in _expected_plan() if r["match"] != "model.layers.*.engram"]
