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
"""Recipe and offline evidence checks for the opt-in eight-rank Flash EP test."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pyarrow.parquet as pq

from hyper_rl.config.loader import load_config
from .st_cases import Case, EXAMPLES
from .st_evidence import _validate_step_row, metrics, read_json, require

ARCH = "DeepseekV41ForCausalLM"
INDEX = "model.safetensors.index.json"
CASE = Case("deepseek-v41-ep", family="deepseek_v41", dp_shard=8)
BASE = EXAMPLES / "gsm8k/configs/deepseek_v41_tiny_gsm8k_8npu.yaml"


def save_json(path: Path, payload: dict) -> None:
    """Write readable reports without allowing non-finite evidence."""
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check_dimensions(actor: dict, text: dict, layers: int) -> None:
    """Require the original expert width, top-k, vocabulary and hidden dimensions."""
    require(actor["num_hidden_layers"] == layers, "Wrong decoder depth")
    for key in ("n_routed_experts", "num_experts_per_tok", "hidden_size", "moe_intermediate_size", "vocab_size"):
        require(actor[key] == text[key] and actor[key] > 0, f"Shape mismatch for {key}")
    require(actor["num_experts_per_tok"] <= actor["n_routed_experts"], "Invalid routing top-k")


def _checkpoint(path: Path) -> dict:
    config = read_json(path / "config.json")
    require(ARCH in config.get("architectures", []), f"Expected {ARCH} in {path}")
    weights = read_json(path / INDEX)["weight_map"]
    require(bool(weights), f"Empty index in {path}")
    for shard in set(weights.values()):
        require((path / shard).is_file(), f"Missing shard {path / shard}")
    require((path / "tokenizer.json").is_file(), f"Missing tokenizer.json in {path}")
    return config


def preflight(root: Path, data: Path, ep: int, *, rollout: bool) -> dict:
    """Validate crop provenance and the raw train split before launching torchrun."""
    manifest = read_json(root / "crop.json")
    original = read_json(Path(manifest["source"]) / "config.json")["text_config"]
    actor = _checkpoint(root / "actor")
    check_dimensions(actor, original, manifest["layers"])
    require(0 < manifest["layers"] < original["num_hidden_layers"], "Expected a strict prefix")
    require(ep in (2, 4, 8) and actor["n_routed_experts"] % ep == 0,
            "DS_EP must be 2, 4 or 8 and divide the original expert count")
    if rollout:
        native = _checkpoint(root / "vllm")["text_config"]
        check_dimensions(native, original, manifest["layers"])
        require((root / "actor/tokenizer.json").read_bytes() == (root / "vllm/tokenizer.json").read_bytes(),
                "Actor and vLLM tokenizer mismatch")
    parquet = pq.ParquetFile(data / "train.parquet")
    names = parquet.schema_arrow.names
    require({"question", "answer"}.issubset(names), f"Need original question/answer columns, found {names}")
    require(parquet.metadata.num_rows >= 2 * CASE.world, "Need at least 16 training rows")
    return actor


def recipe(root: Path, data: Path, output: Path, ep: int, port: int, *, rollout: bool, vllm_ep: bool = False) -> dict:
    """Reuse the production V4.1 overrides and native rollout without replacing routing."""
    config = load_config(str(BASE), [])
    actor = str(root / "actor")
    config["model"].update(weights_path=actor, tokenizer_path=actor)
    config["data"].update(train_path=str(data / "train.parquet"), test_path=str(data / "test.parquet"),
                          max_train_samples=2 * CASE.world, shuffle=False)
    config["evaluation"]["enabled"] = False
    config["logging"].update(experiment_name=f"deepseek-v41-ep{ep}", log_samples=0)
    config["logging"]["wandb"]["directory"] = str(output / "wandb")
    config["rollout"].update(num_return_sequences=2, seed=42)
    config["rollout"]["vllm"].update(model_path=str(root / "vllm") if rollout else actor, port=port,
                                    enable_expert_parallel=rollout and vllm_ep)
    train = config["train"]
    train.update(max_steps=2, prompt_batch_size=1, micro_batch_size=1, response_mini_batch_size=2)
    train["accelerator"].update(ep=ep, edp_shard=CASE.world // ep if ep > 1 else 1)
    train["checkpoint"].update(output_dir=str(output / "checkpoints"), save_final=False)
    if not rollout:
        config["algorithm"]["kl_coef"] = 0.0
    return config


def validate_ranks(output: Path, ep: int, actor: dict, *, rollout: bool) -> list[dict]:
    """Check reciprocal group membership, local expert partitions and actual dispatch."""
    reports = [read_json(output / f"rank{rank}.json") for rank in range(CASE.world)]
    for rank, report in enumerate(reports):
        group = report["group"]
        require(report["rank"] == rank and report["ep"] == ep, f"Rank or EP mismatch on {rank}")
        require(len(group) == len(set(group)) == ep and rank in group, f"Invalid EP group on {rank}")
        require(all(0 <= peer < CASE.world and reports[peer]["group"] == group for peer in group),
                f"Inconsistent EP groups on {rank}")
        require(report["ep_rank"] == group.index(rank), f"Incorrect EP rank on {rank}")
        require(report["edp_shard"] == (CASE.world // ep if ep > 1 else 1), f"Wrong EDP on {rank}")
        if rollout:
            require(report["steps"] == 2, f"Training incomplete on {rank}")
        if ep == 1:
            continue
        require(len(report["layers"]) == actor["num_hidden_layers"], f"Missing EP layers on {rank}")
        for name, layer in report["layers"].items():
            require(layer["experts"] * ep == actor["n_routed_experts"], f"Wrong expert split at {rank}/{name}")
            require(layer["calls"] > 0 and layer["rows"] >= 0, f"Unused EP layer {rank}/{name}")
            if rank != group[0]:
                continue
            rows = sum(reports[peer]["layers"][name]["rows"] for peer in group)
            require(rows > 0, f"No routed rows for {group}/{name}")
            if rollout:
                require(sum(reports[peer]["layers"][name]["backward"] for peer in group) > 0,
                        f"No expert backward for {group}/{name}")
            else:
                expected = sum(reports[peer]["tokens"] for peer in group) * actor["num_experts_per_tok"]
                require(rows == expected, f"{group}/{name} received {rows}, expected {expected} routes")
    return reports


def compare(reference: list[dict], candidate: list[dict], output: Path, atol: float) -> None:
    """Compare every next-token log probability on the same input on every rank."""
    require(math.isfinite(atol) and atol >= 0, "Invalid DS_EP_ATOL")
    deltas = []
    for base, test in zip(reference, candidate, strict=True):
        require(base["input_sha256"] == test["input_sha256"], f"Changed prompt on rank {base['rank']}")
        require(len(base["log_probs"]) == base["tokens"] - 1 == test["tokens"] - 1 > 0, "Invalid token count")
        deltas.extend(abs(a - b) for a, b in zip(base["log_probs"], test["log_probs"], strict=True))
    require(bool(deltas) and all(map(math.isfinite, deltas)), "Empty or non-finite log-probability comparison")
    result = {"tokens": len(deltas), "mean_abs": sum(deltas) / len(deltas), "max_abs": max(deltas),
              "atol": atol, "passed": max(deltas) <= atol}
    save_json(output / "comparison.json", result)
    require(result["passed"], f"EP log-probability mismatch {result}")


def validate_training(output: Path, *, require_grad: bool) -> None:
    """Validate the production publication metrics and distinguish zero-reward smoke runs."""
    rows = metrics(output / "phase-1.log")
    require(set(rows) == {1, 2}, "Expected exactly two training steps")
    changed = False
    for step, row in rows.items():
        positive, _ = _validate_step_row(row, step, CASE)
        changed |= positive
        require(row.get("train/learning_rate", 0) > 0, f"Zero or missing LR at {step}")
        require(row.get("training/rollout_probs_diff_valid") == 1
                and row.get("training/log_probs_valid_tokens", 0) > 0
                and "training/rollout_log_probs_diff_max" in row, f"Missing rollout log probabilities at {step}")
    save_json(output / "training.json", {"nonzero_gradient": changed, "require_grad": require_grad, "steps": rows})
    if not changed:
        print("Both gradient norms are zero. No learning signal demonstrated. Check reward/zero_std_groups.")
    require(changed or not require_grad, "Strict mode requires a positive gradient norm")
