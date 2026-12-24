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
"""Explicit CPU checks for the opt-in Flash ST harness, run from the source checkout."""

from __future__ import annotations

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
from tests.st import _deepseek_v41_crop as crop
from tests.st import deepseek_v41_ep as ep
from tests.st._v41_collectives import _observe


def _inputs(root: Path) -> dict:
    text = {"num_hidden_layers": 40, "n_routed_experts": 384, "num_experts_per_tok": 6,
            "hidden_size": 5120, "moe_intermediate_size": 2304, "vocab_size": 129280}
    ep.save_json(root / "config.json", {"text_config": text})
    ep.save_json(root / "crop.json", {"source": str(root), "layers": 1})
    actor = dict(text, num_hidden_layers=1, model_type="deepseek_v4", architectures=[ep.ARCH])
    native = {"architectures": [ep.ARCH], "model_type": "deepseek_v41", "text_config": dict(text, num_hidden_layers=1)}
    for name, config in (("actor", actor), ("vllm", native)):
        folder = root / name
        folder.mkdir()
        ep.save_json(folder / "config.json", config)
        ep.save_json(folder / ep.INDEX, {"weight_map": {"embed.weight": "part.safetensors"}})
        (folder / "part.safetensors").touch()
        (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    pq.write_table(pa.table({"question": ["q"] * 16, "answer": ["a"] * 16}), root / "train.parquet")
    return actor


@pytest.mark.parametrize("degree,shard", [(1, 1), (2, 4), (4, 2), (8, 1)])
def test_flash_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, degree: int, shard: int) -> None:
    """Pass the production validator without changing the shipped model overrides."""
    _inputs(tmp_path)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: SimpleNamespace(type="npu"))
    config = ep.recipe(tmp_path, tmp_path, tmp_path, degree, 18602, rollout=degree > 1)
    validate_config(resolve_vllm_automatic_limits(config), build_algorithm(config["algorithm"]))
    runtime = build_runtime_config(config)
    assert runtime.accelerator.ep_size == degree
    assert runtime.fsdp_config.edp_shard_size == shard
    assert config["train"]["micro_batch_size"] == 1
    assert config["data"]["prompt_column"] == "question"
    assert config["data"]["answer_column"] == "answer"
    assert config["rollout"]["vllm"]["model_implementation"] == "native"
    assert config["rollout"]["vllm"]["enable_expert_parallel"] is False
    assert config["train"]["plan_overrides"] == ep.load_config(str(ep.BASE), [])["train"]["plan_overrides"]


@pytest.mark.parametrize("degree", [1, 8])
@pytest.mark.parametrize("layers", [[], [1]])
def test_parity_engram_plan(tmp_path, degree, layers):
    """Both parity runs must use the actual actor's Engram layout."""
    actor = _inputs(tmp_path)
    actor.update(num_hidden_layers=2, v41_engram_layer_ids=layers)
    ep.save_json(tmp_path / "actor/config.json", actor)
    cfg = ep.recipe(tmp_path, tmp_path, tmp_path, degree, 18501, rollout=False)
    base = ep.load_config(str(ep.BASE), [])["train"]["plan_overrides"]
    expected = [rule for rule in base if layers or rule["match"] != "model.layers.*.engram"]
    assert cfg["train"]["plan_overrides"] == expected


def test_native_ep_flag(tmp_path: Path) -> None:
    """vLLM Native uses a boolean switch independent of the actor EP degree."""
    config = ep.recipe(tmp_path, tmp_path, tmp_path, 2, 18602, rollout=True, vllm_ep=True)
    assert config["train"]["accelerator"]["ep"] == 2
    vllm = config["rollout"]["vllm"]
    assert vllm["enable_expert_parallel"] is True
    assert "expert_parallel_size" not in vllm


def test_preflight_rejects_bad_inputs(tmp_path: Path) -> None:
    """Different expert counts, invalid degrees and converted data fail before torchrun."""
    actor = _inputs(tmp_path)
    assert ep.preflight(tmp_path, tmp_path, 4, rollout=True) == actor
    with pytest.raises(AssertionError, match="DS_EP"):
        ep.preflight(tmp_path, tmp_path, 3, rollout=True)
    native = tmp_path / "vllm/config.json"
    config = ep.read_json(native)
    config["text_config"]["n_routed_experts"] = 4
    ep.save_json(native, config)
    with pytest.raises(AssertionError, match="n_routed_experts"):
        ep.preflight(tmp_path, tmp_path, 4, rollout=True)
    pq.write_table(pa.table({"prompt": ["q"] * 16, "answer": ["a"] * 16}), tmp_path / "train.parquet")
    with pytest.raises(AssertionError, match="question/answer"):
        ep.preflight(tmp_path, tmp_path, 4, rollout=False)


def test_crop_selects_all_experts_and_scales() -> None:
    """The prefix keeps native projections and their scales, dropping later layers and vision."""
    weights = dict.fromkeys(("embed.weight", "head.weight", "norm.weight", "hc_head_fn"), "part")
    for expert in range(8):
        for projection in ("w1", "w2", "w3"):
            weights[f"layers.0.ffn.experts.{expert}.{projection}.weight"] = "part"
    weights["layers.0.ffn.experts.0.w1.scale"] = "part"
    extra = {"vision.blocks.0.x": "part", "layers.1.attn.wkv.weight": "part", "layers.0.attn.bias_vl": "part"}
    assert crop._select({**weights, **extra}, 1, 8) == weights
    del weights["layers.0.ffn.experts.7.w2.weight"]
    with pytest.raises(ValueError, match="Incomplete routed-expert"):
        crop._select(weights, 1, 8)


def test_native_prefix() -> None:
    """Discard Engram and MTP dependencies outside the retained text prefix."""
    source = {"quantization_config": {"quant_method": "fp8"},
              "text_config": {"n_routed_experts": 384, "engram_layer_ids": [1, 14], "engram_num_embeddings": [100, 200],
                              "compress_ratios": [0, 0, 2], "kv_source_layer_ids": [2],
                              "index_source_layer_ids": [2], "candidate_source_layer_id": 2}}
    result = crop._native_config(source, 1)
    assert "quantization_config" not in result and "quantization_config" in source
    assert result["n_routed_experts"] == 384
    assert result["text_config"]["engram_num_embeddings"] == []
    assert result["text_config"]["candidate_source_layer_id"] == 2
    assert result["text_config"]["compress_ratios"] == [0]


def test_local_expert_probe() -> None:
    """The read-only hook observes real autograd and does not alter the gradient."""
    stats = {"calls": 0, "rows": 0, "backward": 0}
    module = torch.nn.Identity()
    handle = module.register_forward_hook(_observe(stats))
    values = torch.ones(5, 3, requires_grad=True)
    module(values).sum().backward()
    handle.remove()
    assert stats == {"calls": 1, "rows": 5, "backward": 1}
    torch.testing.assert_close(values.grad, torch.ones_like(values))


@pytest.mark.parametrize("fault", ["ok", "group", "rows", "experts", "backward", "missing"])
def test_runtime_evidence(tmp_path: Path, fault: str) -> None:
    """The acceptance decision requires all ranks and real per-layer evidence."""
    for rank in range(8):
        if rank == 7 and fault == "missing":
            continue
        group = list(range(rank // 4 * 4, rank // 4 * 4 + 4))
        if rank == 3 and fault == "group":
            group[0] = 7
        layer = {"calls": 1, "rows": 11 if fault == "rows" else 12, "experts": 95 if fault == "experts" else 96,
                 "backward": int(fault != "backward")}
        ep.save_json(tmp_path / f"rank{rank}.json", {"rank": rank, "ep": 4, "edp_shard": 2, "ep_rank": rank % 4,
                     "steps": 2, "tokens": 2, "group": group, "layers": {"model.layers.0.mlp": layer}})
    actor = {"num_hidden_layers": 1, "n_routed_experts": 384, "num_experts_per_tok": 6}
    if fault == "ok":
        assert len(ep.validate_ranks(tmp_path, 4, actor, rollout=False)) == 8
        assert len(ep.validate_ranks(tmp_path, 4, actor, rollout=True)) == 8
    else:
        with pytest.raises(AssertionError, match="EP groups|routes|expert|Missing evidence"):
            ep.validate_ranks(tmp_path, 4, actor, rollout=fault == "backward")


def test_forward_decision(tmp_path: Path) -> None:
    """Reject drift and mismatched prompt tokens even if each run completed."""
    base = {"rank": 0, "tokens": 2, "input_sha256": "same", "log_probs": [-1.0]}
    ep.compare([base], [base], tmp_path, 0)
    with pytest.raises(AssertionError, match="log-probability mismatch"):
        ep.compare([base], [dict(base, log_probs=[-1.1])], tmp_path, 0.05)
    assert not ep.read_json(tmp_path / "comparison.json")["passed"]
    with pytest.raises(AssertionError, match="Changed prompt"):
        ep.compare([base], [dict(base, input_sha256="other")], tmp_path, 0.05)


@pytest.mark.parametrize("fault", ["ok", "lr", "buckets", "zero", "probs"])
def test_training_decision(tmp_path: Path, fault: str) -> None:
    """Missing sampling data, zero LR and incomplete weight publication must fail."""
    records = []
    for step in (1, 2):
        row = {"train/global_step": step, "policy/version": step, "train/optimizer_steps": 1,
               "train/total_loss": 0, "train/learning_rate": 0 if fault == "lr" else 1e-5,
               "train/gradient_norm": 0 if fault == "zero" else 1, "train/valid_tokens": 3,
               "rollout/generated_tokens": 3, "training/rollout_probs_diff_valid": int(fault != "probs"),
               "training/log_probs_valid_tokens": 3, "training/rollout_log_probs_diff_max": 0.01,
               "weight_sync/last_full_gather": 1, "weight_sync/streaming_bucket_count": 2,
               "weight_sync/streaming_acked_buckets": 1 if fault == "buckets" else 2,
               "weight_sync/streaming_released_buckets": 2, "weight_sync/streaming_max_inflight_buckets": 1,
               "weight_sync/streaming_max_gathered_bytes": 16, "weight_sync/streaming_max_packed_bytes": 16}
        records.append(f"step={step} | " + ", ".join(f"{key}={value}" for key, value in row.items()))
    (tmp_path / "phase-1.log").write_text("\n".join(records), encoding="utf-8")
    if fault in ("ok", "zero"):
        ep.validate_training(tmp_path, require_grad=False)
        assert ep.read_json(tmp_path / "training.json")["nonzero_gradient"] == (fault == "ok")
    if fault != "ok":
        with pytest.raises(AssertionError, match="LR|buckets|positive gradient|log probabilities"):
            ep.validate_training(tmp_path, require_grad=True)


def test_monitor_cleanup_on_error():
    """A failed setup must not leave an expert hook installed."""
    from tests.st._v41_collectives import monitor_handles

    module = torch.nn.Identity()
    calls = []
    with pytest.raises(RuntimeError, match="setup"), monitor_handles() as handles:
        handles.append(module.register_forward_hook(lambda *_: calls.append(True)))
        raise RuntimeError("setup")
    module(torch.ones(1))
    assert not calls


def test_dataset_prefers_answer(tmp_path):
    """Both spellings may coexist in an original training split."""
    table = pa.table({"question": ["q"], "answer": ["a"], "ansower": ["other"]})
    pq.write_table(table, tmp_path / "train.parquet")
    assert ep.validate_dataset(tmp_path, 1) == "answer"
