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
"""Prepare text-only Flash checkpoints from a released, indexed V4.1 checkpoint."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import re

from hyper_parallel.components.checkpoint.quantized_hf_storage import (
    build_quantized_hf_reader,
    validate_quantization_config,
)
from hyper_parallel.models.deepseek_v41.adapter.validation.cropped_model import (
    _write_hf_crop_index,
    build_layer_cropped_config,
    select_layer_crop_parameters,
)
from safetensors import safe_open
from safetensors.torch import save_file

from .deepseek_v41_ep import ARCH, INDEX, check_dimensions, read_json, save_json


def _select(weights: dict, layers: int, experts: int) -> dict:
    """Use the same native names and scale companions as HP's validation loader."""
    names = select_layer_crop_parameters(list(weights), text_layers=layers, vision_layers=0)
    keep = {key for key in names if not key.endswith(".bias_vl")}
    keep.update({"hc_head_fn", "hc_head_base", "hc_head_scale"}.intersection(weights))
    for name in tuple(keep):
        if name.endswith(".weight"):
            for suffix in ("scale", "weight_scale_inv"):
                if name[:-6] + suffix in weights:
                    keep.add(name[:-6] + suffix)
    for key in ("embed.weight", "head.weight", "norm.weight"):
        if key not in keep:
            raise ValueError(f"Missing released tensor {key}")
    for layer in range(layers):
        for projection in ("w1", "w2", "w3"):
            expected = {f"layers.{layer}.ffn.experts.{i}.{projection}.weight" for i in range(experts)}
            if expected - keep:
                raise ValueError(f"Incomplete routed-expert set, e.g. {min(expected - keep)}")
    return {name: weights[name] for name in sorted(keep)}


def _native_config(original: dict, layers: int) -> dict:
    """Keep vLLM's composite schema while selecting the same text-only prefix."""
    config = deepcopy(original)
    config.pop("quantization_config", None)
    text = config["text_config"]
    # Hyper-RL's native worker reads hf_config.n_routed_experts when verifying publication.
    config["n_routed_experts"] = text["n_routed_experts"]
    text["num_hidden_layers"] = layers
    if "engram_num_embeddings" in text:
        text["engram_num_embeddings"] = [
            size for layer, size in zip(text["engram_layer_ids"], text["engram_num_embeddings"], strict=True)
            if layer < layers
        ]
    for key in ("engram_layer_ids", "kv_source_layer_ids", "index_source_layer_ids"):
        text[key] = [index for index in text[key] if index < layers]
    if text["candidate_source_layer_id"] >= layers:
        text.update(candidate_source_layer_id=-1, candidate_topk_blocks=0)
    text.update(compress_ratios=text["compress_ratios"][:layers], num_nextn_predict_layers=0,
                dspark_target_layer_ids=[])
    return config


def _export_native(actor: Path, native: Path, selected: dict) -> None:
    """Write only retained tensors. Native loaders may enumerate entire physical shards."""
    reader = build_quantized_hf_reader(actor)
    logical = reader.load_metadata().state_dict_metadata if reader is not None else None
    by_file = defaultdict(list)
    for key, filename in selected.items():
        if logical is None or key in logical:
            by_file[filename].append(key)
    weight_map = {}
    tensors = {}
    size = pending = 0

    def flush() -> None:
        filename = f"model-{len(set(weight_map.values())) + 1:05d}.safetensors"
        save_file(tensors, str(native / filename), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(tensors, filename))
        tensors.clear()

    for filename, keys in by_file.items():
        with safe_open(str(actor / filename), framework="pt", device="cpu") as handle:
            for key in keys:
                if logical is not None and len(logical[key].size) == 2:
                    tensor = reader.read_region(key, (0, 0), tuple(logical[key].size))
                else:
                    tensor = handle.get_tensor(key)
                tensors[key] = tensor.contiguous()
                pending += tensor.nbytes
                size += tensor.nbytes
                if pending >= 1024 ** 3:
                    flush()
                    pending = 0
    if tensors:
        flush()
    if not weight_map:
        raise ValueError("No native weights were exported")
    save_json(native / INDEX, {"metadata": {"total_size": size}, "weight_map": weight_map})


def _link_assets(source: Path, destination: Path) -> None:
    """Share the released tokenizer and compressed token map without copying weights."""
    for asset in source.iterdir():
        if (asset.is_file() and asset.name not in ("config.json", INDEX)
                and not re.search(r"\.(safetensors|bin|pt|pth|py)$", asset.name)
                and not (destination / asset.name).exists()):
            (destination / asset.name).symlink_to(asset.resolve())


def main() -> None:
    """Create a fresh model pair and record source dimensions for subsequent tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--engram-assets", type=Path)
    parser.add_argument("--actor-only", action="store_true", help="Skip native rollout export")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source in output.parents or output.exists():
        parser.error("Use a new output directory outside the released checkpoint")
    original = read_json(source / "config.json")
    if original.get("model_type") != "deepseek_v41" or ARCH not in original.get("architectures", []):
        parser.error("Expected the original composite DeepSeek-V4.1 checkpoint")
    text = original["text_config"]
    if not 1 <= args.layers < text["num_hidden_layers"]:
        parser.error("Select a nonempty, strictly shorter decoder prefix")
    if any(layer < args.layers for layer in text["engram_layer_ids"]) and not args.engram_assets:
        parser.error("Retained Engram layers require --engram-assets from this release")
    quantization = original.get("quantization_config")
    if quantization:
        validate_quantization_config(quantization)
    selected = _select(read_json(source / INDEX)["weight_map"], args.layers, text["n_routed_experts"])
    actor, native = output / "actor", output / "vllm"
    output.mkdir(parents=True, exist_ok=False)
    config = build_layer_cropped_config(
        original, actor, text_layers=args.layers, vision_layers=0,
        engram_assets_path=str(args.engram_assets.resolve()) if args.engram_assets else None,
    )
    if quantization:
        config.quantization_config = quantization
        config.save_pretrained(actor)
    check_dimensions(read_json(actor / "config.json"), text, args.layers)
    _write_hf_crop_index(source, actor, selected, quantization)
    _link_assets(source, actor)
    if not args.actor_only:
        native.mkdir()
        _export_native(actor, native, selected)
        save_json(native / "config.json", _native_config(original, args.layers))
        _link_assets(source, native)
    manifest = {"source": str(source), "layers": args.layers, "original_layers": text["num_hidden_layers"],
                "experts": text["n_routed_experts"], "top_k": text["num_experts_per_tok"],
                "actor_only": args.actor_only, "selected_tensors": len(selected)}
    save_json(output / "crop.json", manifest)
    print(f"Prepared {output} {manifest}", flush=True)


if __name__ == "__main__":
    main()
