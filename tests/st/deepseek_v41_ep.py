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

from importlib.util import find_spec
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from hyper_rl.config.deepseek_v41 import checkpoint_text
from hyper_rl.config.loader import load_config
from .st_cases import Case, EXAMPLES
from .st_evidence import _validate_step_row, metrics, read_json, require

ARCH = "DeepseekV41ForCausalLM"
INDEX = "model.safetensors.index.json"
PROFILES = {"3l16e": (3, 16), "2l16e": (2, 16), "4l8e": (4, 8)}
MAX_BYTES = 8_000_000_000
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


def _check_compact(folder: Path, text: dict, manifest: dict) -> None:
    """Reject stale full-size crops and mismatched router or expert tensors before torchrun."""
    from safetensors import safe_open

    index = read_json(folder / INDEX)
    weights = index["weight_map"]
    layers, experts = PROFILES[manifest["profile"]]
    require(not text.get("engram_layer_ids") and not text.get("v41_engram_layer_ids")
            and not any(".engram." in key for key in weights), "Compact crops cannot include Engram")
    require(index["metadata"]["total_size"] == manifest["weight_bytes"] <= MAX_BYTES,
            "Invalid compact weight size or over 8 GB")
    files = set(weights.values())
    require(files == {path.name for path in folder.glob("*.safetensors")}, "Unexpected checkpoint shards")
    require(sum((folder / name).stat().st_size for name in files) <= MAX_BYTES, "Checkpoint exceeds 8 GB")
    expected = {f"layers.{i}.ffn.experts.{j}.w{p}.weight" for i in range(layers)
                for j in range(experts) for p in (1, 2, 3)}
    require({key for key in weights if ".ffn.experts." in key} == expected, "Wrong routed expert IDs")
    for i in range(layers):
        for name, shape in (("weight", [experts, text["hidden_size"]]), ("bias", [experts])):
            key = f"layers.{i}.ffn.gate.{name}"
            with safe_open(str(folder / weights[key]), framework="np") as handle:
                require(handle.get_slice(key).get_shape() == shape, f"Wrong router shape for {key}")


def _check_rollout_cache(native: dict, original: dict) -> None:
    """Ascend V4.1 allocates SWA pages alongside long KV and indexer pages."""
    compressed = {i for i, ratio in enumerate(native.get("compress_ratios", [])) if ratio > 0}
    sources = compressed.intersection(native.get("kv_source_layer_ids", []))
    require(sources and sources.issubset(native.get("index_source_layer_ids", [])),
            "V4.1 rollout needs compressed KV and indexer layers. Prepare --profile 3l16e in a new DS_EP_CROP")
    blocks = native.get("candidate_topk_blocks")
    boundary = native.get("candidate_source_layer_id")
    require(isinstance(blocks, int) and 0 < blocks <= 2048 and blocks % 64 == 0
            and isinstance(boundary, int) and 0 <= boundary < original["num_hidden_layers"]
            and blocks == original.get("candidate_topk_blocks")
            and boundary == original.get("candidate_source_layer_id"),
            "Invalid candidate_topk_blocks or candidate_source_layer_id. "
            "Run bash scripts/run_deepseek_v41_ep.sh repair-indexer")


def repair_rollout(root: Path, *, indexer_only: bool = False) -> None:
    """Repair known text-only rollout config mismatches without touching weights."""
    manifest = read_json(root / "crop.json")
    profile = manifest.get("profile")
    require(profile in ("3l16e", "4l8e"), "Expected a 3l16e or 4l8e rollout crop")
    original = read_json(Path(manifest["source"]) / "config.json")["text_config"]
    path = root / "vllm/config.json"
    require(not path.is_symlink() and path.resolve().parent == root.resolve() / "vllm",
            "Expected a local vllm/config.json")
    config = read_json(path)
    native = config["text_config"]
    require((native["num_hidden_layers"], native["n_routed_experts"]) == PROFILES[profile],
            "Unexpected rollout dimensions")
    changed = []
    if (native["candidate_source_layer_id"], native["candidate_topk_blocks"]) == (-1, 0):
        for key in ("candidate_source_layer_id", "candidate_topk_blocks"):
            native[key] = original[key]
            changed.append(key)
    _check_rollout_cache(native, original)
    vision = config.get("vision_config") or {}
    if not indexer_only and vision.get("num_hidden_layers", 0):
        weights = read_json(path.parent / INDEX)["weight_map"]
        require(not any(k.endswith(".bias_vl") or k.startswith("vision.") for k in weights),
                "Refusing to disable vision for a checkpoint containing vision weights")
        vision["num_hidden_layers"] = 0
        changed.append("vision_config.num_hidden_layers")
    if not changed:
        print("No changes needed")
        return
    with TemporaryDirectory(dir=path.parent) as staging:
        updated = Path(staging) / path.name
        save_json(updated, config)
        updated.chmod(path.stat().st_mode & 0o777)
        updated.replace(path)
    print(f"Updated {changed} in {path}")


def preflight(root: Path, data: Path, ep: int, *, rollout: bool, world: int = CASE.world,
              answer_column: str = "answer", profile: str | None = None) -> dict:
    """Validate crop provenance and the raw train split before launching torchrun."""
    manifest = read_json(root / "crop.json")
    original = read_json(Path(manifest["source"]) / "config.json")["text_config"]
    actor = _checkpoint(root / "actor")
    if profile:
        require(manifest.get("profile") == profile, f"Expected {profile}, prepare a new DS_EP_CROP")
    if manifest.get("profile"):
        layers, experts = PROFILES[manifest["profile"]]
        require(original["n_routed_experts"] == 384 and (manifest["layers"], manifest["experts"]) == (layers, experts),
                "Invalid Flash profile")
        original = dict(original, n_routed_experts=experts)
        _check_compact(root / "actor", actor, manifest)
    check_dimensions(actor, original, manifest["layers"])
    require(0 < manifest["layers"] < original["num_hidden_layers"], "Expected a strict prefix")
    require(ep in (2, 4, 8, 16) and world % ep == 0 and actor["n_routed_experts"] % ep == 0,
            "DS_EP must divide the training world and the retained expert count")
    if rollout:
        config = _checkpoint(root / "vllm")
        native = config["text_config"]
        check_dimensions(native, original, manifest["layers"])
        if manifest.get("profile"):
            require((config.get("vision_config") or {}).get("num_hidden_layers", 0) == 0,
                    "Text-only rollout cannot publish gate.bias_vl. "
                    "Run bash scripts/run_deepseek_v41_ep.sh repair-rollout")
            _check_rollout_cache(native, original)
            _check_compact(root / "vllm", native, manifest)
            require(read_json(root / "actor" / INDEX) == read_json(root / "vllm" / INDEX), "Weight indices differ")
        require((root / "actor/tokenizer.json").read_bytes() == (root / "vllm/tokenizer.json").read_bytes(),
                "Actor and vLLM tokenizer mismatch")
    parquet = pq.ParquetFile(data / "train.parquet")
    names = parquet.schema_arrow.names
    if answer_column == "answer" and "answer" not in names and "ansower" in names:
        answer_column = "ansower"
    require({"question", answer_column}.issubset(names),
            f"Need original question/{answer_column} columns, found {names}")
    require(parquet.metadata.num_rows >= 2 * world, f"Need at least {2 * world} training rows")
    return actor


def recipe(root: Path, data: Path, output: Path, ep: int, port: int, *, rollout: bool, vllm_ep: bool = False,
           actor_path: Path | None = None) -> dict:
    """Reuse the production V4.1 overrides and native rollout without replacing routing."""
    config = load_config(str(BASE), [])
    actor_path = actor_path or root / "actor"
    actor = str(actor_path)
    plan = config["train"]["plan_overrides"]
    if find_spec("hyper_parallel.models.deepseek_v41.checkpoint_mapping") is not None:
        # The new decoder constructs these families directly. Keep vocabulary and EP method rules.
        direct = {"PipelinedMhc", "Engram", "CompressedSparseAttention2"}
        targets = {f"hyper_parallel.components.modules.{name}" for name in direct}
        plan[:] = [rule for rule in plan
                   if rule.get("replace", {}).get("implementation", {}).get("_target_") not in targets]
        # The model-family refactor moved the EP factory out of adapter.distributed.
        for rule in plan:
            if rule["match"] == "*.mlp.forward":
                rule["replace"]["implementation"]["_target_"] = (
                    "hyper_parallel.models.deepseek_v41.deepseek_v41_spec.deepseek_v41_ep_compute_fn"
                )
    # The Tiny template requires Engram. Only an explicitly empty layer list omits it.
    if (actor_path / "config.json").is_file() and checkpoint_text(actor_path).get("engram_layer_ids") == []:
        plan[:] = [rule for rule in plan if rule["match"] != "model.layers.*.engram"]
    config["model"].update(weights_path=actor, tokenizer_path=actor)
    config["data"].update(train_path=str(data / "train.parquet"), test_path=str(data / "test.parquet"),
                          max_train_samples=2 * CASE.world, shuffle=False)
    if (data / "train.parquet").is_file():
        columns = pq.ParquetFile(data / "train.parquet").schema_arrow.names
        if "answer" not in columns and "ansower" in columns:
            config["data"]["answer_column"] = "ansower"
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
    check_rank_reports(reports, ep, actor, rollout=rollout, completed=2, world=CASE.world)
    return reports


def check_rank_reports(reports: list[dict], ep: int, actor: dict, *, rollout: bool, completed: int, world: int) -> None:
    """Validate the full training world for a forward run or a completed RL step."""
    require(len(reports) == world, "Missing rank reports")
    for rank, report in enumerate(reports):
        group = report["group"]
        require(report["rank"] == rank and report["ep"] == ep, f"Rank or EP mismatch on {rank}")
        require(len(group) == len(set(group)) == ep and rank in group, f"Invalid EP group on {rank}")
        require(all(0 <= peer < world and reports[peer]["group"] == group for peer in group),
                f"Inconsistent EP groups on {rank}")
        require(report["ep_rank"] == group.index(rank), f"Incorrect EP rank on {rank}")
        require(report["edp_shard"] == (world // ep if ep > 1 else 1), f"Wrong EDP on {rank}")
        if rollout:
            require(report["steps"] == completed, f"Training incomplete on {rank}")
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


def check_traffic(reports: list[dict], *, cross_host: bool) -> None:
    """Require actual expert shards and reciprocal nonlocal floating-point payloads in both directions."""
    for rank, report in enumerate(reports):
        if report["ep"] == 1:
            continue
        for layer in report["layers"].values():
            for key in ("gate_up_proj", "down_proj"):
                require(layer["local_weights"][key][0] == layer["experts"], f"Wrong weight shard on {rank}")
        group = report["group"]
        if rank != group[0]:
            continue
        for phase in ("forward", "backward"):
            remote = 0
            for i, src in enumerate(group):
                row = reports[src]["traffic"][phase]
                require(row["calls"] > 0, f"No {phase} EP exchange on {src}")
                for j, dst in enumerate(group):
                    sent = row["sent"][j]
                    received = reports[dst]["traffic"][phase]["received"][i]
                    require(sent == received and sent >= 0, f"Unmatched {phase} exchange {src}->{dst}")
                    if src != dst and (not cross_host or reports[src]["host"] != reports[dst]["host"]):
                        remote += sent
            require(remote > 0, f"No remote {phase} payload in {group}")


def _log_prob_report(reference: list[dict], candidate: list[dict], atol: float) -> dict:
    """Keep rank and zero-based prediction offsets without exporting prompt content."""
    require(math.isfinite(atol) and atol >= 0, "Invalid DS_EP_ATOL")
    deltas = []
    ranks = []
    for base, test in zip(reference, candidate, strict=True):
        require(base["input_sha256"] == test["input_sha256"], f"Changed prompt on rank {base['rank']}")
        require(len(base["log_probs"]) == base["tokens"] - 1 == test["tokens"] - 1 > 0, "Invalid token count")
        errors = [abs(a - b) for a, b in zip(base["log_probs"], test["log_probs"], strict=True)]
        deltas.extend(errors)
        ranks.append({"rank": base["rank"], "max_abs": max(errors), "worst_index": errors.index(max(errors)),
                      "over_atol": sum(x > atol for x in errors)})
    require(bool(deltas) and all(map(math.isfinite, deltas)), "Empty or non-finite log-probability comparison")
    return {"tokens": len(deltas), "mean_abs": sum(deltas) / len(deltas), "max_abs": max(deltas),
            "atol": atol, "passed": max(deltas) <= atol, "over_atol": sum(r["over_atol"] for r in ranks),
            "ranks": ranks}


def compare(reference: list[dict], candidate: list[dict], output: Path, atol: float) -> None:
    """Compare every next-token log probability on the same input on every rank."""
    result = _log_prob_report(reference, candidate, atol)
    save_json(output / "comparison.json", result)
    require(result["passed"], f"EP log-probability mismatch {result}")


PARITY_PAIRS = {**dict.fromkeys("acdefghi", (1, 8)), "b1": (1, 1), "b8": (8, 8)}


def parity_pair(case: str) -> tuple:
    """Separate repeated runs so the candidate cannot overwrite its reference."""
    left, right = PARITY_PAIRS[case]
    return ((f"ep{left}", left), ("repeat" if left == right else f"ep{right}", right))


def check_parity(output: Path, actor: dict, case: str = "a", *, enforce: bool = True) -> dict:
    """Check next-token probabilities, NLL and all materialized global parameter gradients."""
    pair = parity_pair(case)
    base, test = [validate_ranks(output / name, degree, actor, rollout=False) for name, degree in pair]
    for reports, (_, degree) in zip((base, test), pair, strict=True):
        require(all(r.get("parity_case", "a") == case for r in reports), "Inconsistent TC04 case")
        check_rank_reports(reports, degree, actor, rollout=True, completed=1, world=8)
        check_traffic(reports, cross_host=False)
        if case != "a":
            require(all(len(r["moe"]) == 3 for r in reports), "Missing diagnostic MoE layers")
            if case in ("e", "f", "h") or (case in ("c", "d") and degree == 8):
                require(all(r["forward_diagnostic_calls"] == 3 for r in reports), "Diagnostic path did not run")
    if case in ("c", "f"):
        require(all(m["changed_tokens"] == 0 for r in test for m in r["moe"].values()),
                "EP8 did not replay the EP1 expert sets")
    if case == "h":
        require(all(r.get("forward_aligned") == 3 for r in test), "Missing HP local expert calls")
    if case == "f":
        require(all(r.get("forward_replays") == 3 for r in test), "Missing combined replay")
    if case == "g":
        for row in test:
            stages = row.get("expert_trace", {})
            require(len(stages) == 3 and all(t["matched"] > 0 and t["experts"] for t in stages.values()),
                    "Missing per-expert trace")
    if case == "i":
        for row in test:
            checks = row.get("transport", {})
            require(len(checks) == 3 and all(t["slots"] == 6 * row["tokens"] for t in checks.values()),
                    "Invalid EP transport evidence")
    gradients = read_json(output / pair[1][0] / "gradients.json")
    baseline = read_json(output / pair[0][0] / "gradients.json")
    require(gradients.keys() == baseline.keys() and gradients, "Gradient coverage mismatch")
    for records in (baseline, gradients):
        require(any(".experts." in name and row["norm"] > 0 for name, row in records.items()),
                "No nonzero expert gradient")
    failed = [name for name, row in gradients.items() if row["relative_l2"] > 0.05 and row["max_abs"] > 1e-5]
    nll = max(abs(a["nll"] - b["nll"]) for a, b in zip(base, test, strict=True))
    require(all(a["logit_shape"] == b["logit_shape"] for a, b in zip(base, test, strict=True)),
            "Logit shapes differ")
    logits = max(row["logits"]["relative_l2"] for row in test)
    forward = _log_prob_report(base, test, 0.05)
    save_json(output / "comparison.json", forward)
    passed = forward["passed"] and not failed and nll <= 0.01 and logits <= 0.01
    if case == "i":
        transport_ok = all(t["exact"] for row in test for t in row["transport"].values())
        passed = passed and transport_ok
    ranks = [{"rank": b["rank"], "nll_delta": abs(a["nll"] - b["nll"]),
              "logit_relative_l2": b["logits"]["relative_l2"], "moe": b.get("moe")}
             for a, b in zip(base, test, strict=True)]
    result = {"case": case, "degrees": list(PARITY_PAIRS[case]), "diagnostic": case != "a",
              "passed": passed, "max_nll_delta": nll, "max_logit_relative_l2": logits,
              "gradient_tensors": len(gradients), "failed_gradients": failed, "forward": forward, "ranks": ranks}
    if case == "i":
        result["transport_passed"] = transport_ok
    if case in ("g", "i"):
        key = "expert_trace" if case == "g" else "transport"
        for rank, candidate in zip(ranks, test, strict=True):
            rank[key] = candidate[key]
    save_json(output / "parity.json", result)
    if enforce:
        require(passed, f"TC04-{case.upper()} parity failed: log-prob max {forward['max_abs']}, logits {logits}, "
                f"NLL delta {nll}, failed gradients {len(failed)}. See {output / 'parity.json'}")
    return result


def check_metrics(rows: dict, steps: int) -> bool:
    """Check every requested GRPO publication, including the final step."""
    require(steps >= 2 and set(rows) == set(range(1, steps + 1)), "Incomplete GRPO steps")
    changed = False
    for step, row in rows.items():
        positive, _ = _validate_step_row(row, step, CASE)
        changed |= positive
        require(row.get("train/learning_rate", 0) > 0, f"Zero or missing LR at {step}")
        require(row.get("training/rollout_probs_diff_valid") == 1
                and row.get("training/log_probs_valid_tokens", 0) > 0
                and "training/rollout_log_probs_diff_max" in row, f"Missing rollout log probabilities at {step}")
    return changed


def validate_training(output: Path, *, require_grad: bool) -> None:
    """Validate the production publication metrics and distinguish zero-reward smoke runs."""
    rows = metrics(output / "phase-1.log")
    changed = check_metrics(rows, 2)
    save_json(output / "training.json", {"nonzero_gradient": changed, "require_grad": require_grad, "steps": rows})
    if not changed:
        print("Both gradient norms are zero. No learning signal demonstrated. Check reward/zero_std_groups.")
    require(changed or not require_grad, "Strict mode requires a positive gradient norm")
