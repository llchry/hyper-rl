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
from importlib.util import find_spec
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from hyper_parallel.components.checkpoint.quantized_hf_storage import (
    build_quantized_hf_reader,
    validate_quantization_config,
)
from safetensors import safe_open
from safetensors.torch import save_file

from .deepseek_v41_ep import ARCH, INDEX, MAX_BYTES, PROFILES, check_dimensions, read_json, save_json


def _build_prefix_config(source, destination, *, text_layers, vision_layers=0, engram_assets_path=None):
    """Translate released text fields into the model recipe used by current HyperParallel."""
    from hyper_parallel.models.deepseek_v41.configuration_deepseek_v41 import build_config

    text = source["text_config"]
    if vision_layers or not 1 <= text_layers <= text["num_hidden_layers"]:
        raise ValueError("Expected a nonempty text-only decoder prefix")
    fields = {key: text[key] for key in (
        "vocab_size", "hidden_size", "moe_intermediate_size", "num_attention_heads", "num_key_value_heads",
        "head_dim", "q_lora_rank", "o_lora_rank", "o_groups", "num_experts_per_tok", "n_routed_experts",
        "n_shared_experts", "scoring_func", "norm_topk_prob", "routed_scaling_factor", "max_position_embeddings",
        "rope_theta", "compress_rope_theta", "hc_mult", "hc_sinkhorn_iters", "hc_eps", "swiglu_limit",
        "sliding_window", "index_n_heads", "index_head_dim", "index_topk", "hidden_act", "initializer_range",
        "rms_norm_eps", "tie_word_embeddings", "attention_bias", "attention_dropout",
    )}
    fields.update({key: source[key] for key in ("pad_token_id", "bos_token_id", "eos_token_id")})
    for key in ("kv_source_layer_ids", "index_source_layer_ids", "engram_layer_ids"):
        fields["v41_" + key] = [i for i in text[key] if i < text_layers]
    candidate = text.get("candidate_source_layer_id", -1)
    fields.update(
        num_hidden_layers=text_layers, partial_rotary_factor=text["qk_rope_head_dim"] / text["head_dim"],
        rope_parameters=deepcopy(text["rope_scaling"]), v41_compress_ratios=text["compress_ratios"][:text_layers],
        v41_candidate_source_layer_id=candidate if candidate < text_layers else -1,
        v41_candidate_topk_blocks=text.get("candidate_topk_blocks", 0) if candidate < text_layers else 0,
        v41_candidate_block_size=text.get("candidate_block_size", 1), v41_engram_head_dim=text["engram_head_dim"],
        v41_model_mode="validation_crop", v41_vision_num_hidden_layers=0,
    )
    if fields["v41_engram_layer_ids"]:
        from hyper_parallel.models.deepseek_v41.engram_assets import _released_engram_assets

        if not engram_assets_path:
            raise ValueError("Retained Engram layers require --engram-assets")
        assets = _released_engram_assets(source, engram_assets_path)
    else:
        assets = dict(source_model_type=source["model_type"], num_hidden_layers=text_layers, layer_ids=[],
                      num_embeddings=[], head_dim=text["engram_head_dim"], bucket_base=text["engram_vocab_size"],
                      table_pad_multiple=1)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "engram_assets.json"
    save_json(path, assets)
    config = build_config(fields, str(path))
    config.save_pretrained(destination)
    return config


# Detect the layout without swallowing errors from dependencies inside either implementation.
if find_spec("hyper_parallel.models.deepseek_v41.checkpoint_mapping") is not None:
    from hyper_parallel.models.deepseek_v41.checkpoint_mapping import (
        _write_hf_crop_index, select_layer_crop_parameters,
    )
    build_layer_cropped_config = _build_prefix_config
else:
    from hyper_parallel.models.deepseek_v41.adapter.validation.cropped_model import (
        _write_hf_crop_index, build_layer_cropped_config, select_layer_crop_parameters,
    )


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
    # The text-only export omits gate.bias_vl. Ascend registers that parameter
    # whenever vLLM flattens a nonzero vision depth into vision_n_layers.
    if config.get("vision_config"):
        config["vision_config"]["num_hidden_layers"] = 0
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
    # Keep the original candidate boundary even outside the prefix. Ascend compares
    # index_source > candidate_source and validates the block count even in mode 3.
    text.update(compress_ratios=text["compress_ratios"][:layers], num_nextn_predict_layers=0,
                dspark_target_layer_ids=[])
    return config


def _export_native(actor: Path, native: Path, selected: dict, *, router: tuple | None = None) -> int:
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
                if router and ".ffn.gate." in key:
                    original, retained, width = router
                    expected = {"weight": (original, width), "bias": (original,)}
                    if tuple(tensor.shape) != expected.get(key.rsplit(".", 1)[-1]):
                        raise ValueError(f"Unexpected router tensor {key}: {tensor.shape}")
                    tensor = tensor[:retained].clone()
                tensors[key] = tensor.contiguous()
                pending += tensor.nbytes
                size += tensor.nbytes
                if router and size > MAX_BYTES:
                    raise ValueError(f"Export exceeds {MAX_BYTES} bytes at {key}")
                if pending >= 1024 ** 3:
                    flush()
                    pending = 0
    if tensors:
        flush()
    if not weight_map:
        raise ValueError("No native weights were exported")
    save_json(native / INDEX, {"metadata": {"total_size": size}, "weight_map": weight_map})
    return size


def _compact(source: Path, output: Path, original: dict, profile: str) -> None:
    """Select matching expert and gate prefixes before materializing one shared checkpoint."""
    layers, experts = PROFILES[profile]
    model = deepcopy(original)
    text = model["text_config"]
    released = text["n_routed_experts"]
    if released != 384 or not 0 < text["num_experts_per_tok"] <= experts:
        raise ValueError("Expected 384-expert Flash with a compatible top-k")
    text.update(n_routed_experts=experts, engram_layer_ids=[], engram_num_embeddings=[])
    model.pop("quantization_config", None)
    selected = _select(read_json(source / INDEX)["weight_map"], layers, experts)
    for key in list(selected):
        match = re.search(r"\.ffn\.experts\.(\d+)\.", key)
        if ".engram." in key or (match and int(match[1]) >= experts):
            del selected[key]
    for layer in range(layers):
        for suffix in ("weight", "bias"):
            key = f"layers.{layer}.ffn.gate.{suffix}"
            if key not in selected:
                raise ValueError(f"Missing router tensor {key}")
    actor, native = output / "actor", output / "vllm"
    output.mkdir(parents=True, exist_ok=False)
    build_layer_cropped_config(model, actor, text_layers=layers, vision_layers=0)
    check_dimensions(read_json(actor / "config.json"), text, layers)
    native.mkdir()
    save_json(native / "config.json", _native_config(model, layers))
    with TemporaryDirectory(dir=output) as staging:
        view = Path(staging)
        save_json(view / "config.json", original)
        _write_hf_crop_index(source, view, selected, original.get("quantization_config"))
        size = _export_native(view, actor, selected, router=(released, experts, text["hidden_size"]))
    if sum(shard.stat().st_size for shard in actor.glob("*.safetensors")) > MAX_BYTES:
        raise ValueError("Exported weights including safetensors headers exceed 8 GB")
    for shard in actor.glob("*.safetensors"):
        (native / shard.name).symlink_to(shard.resolve())
    save_json(native / INDEX, read_json(actor / INDEX))
    for folder in (actor, native):
        _link_assets(source, folder)
    manifest = {"source": str(source), "layers": layers, "experts": experts, "profile": profile,
                "original_layers": text["num_hidden_layers"], "original_experts": released,
                "top_k": text["num_experts_per_tok"], "engram": False, "weight_bytes": size,
                "actor_only": False, "selected_tensors": len(selected)}
    save_json(output / "crop.json", manifest)
    print(f"Prepared {output} {manifest}", flush=True)


def _link_assets(source: Path, destination: Path) -> None:
    """Share the released tokenizer and compressed token map without copying weights."""
    for asset in source.iterdir():
        if (asset.is_file() and asset.name not in ("config.json", INDEX, "engram_assets.json")
                and not re.search(r"\.(safetensors|bin|pt|pth|py)$", asset.name)
                and not (destination / asset.name).exists()):
            (destination / asset.name).symlink_to(asset.resolve())


def main() -> None:
    """Create a fresh model pair and record source dimensions for subsequent tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--profile", choices=PROFILES, help="Expert prefix without Engram (default 3l16e)")
    selection.add_argument("--layers", type=int, help="Legacy prefix retaining every expert")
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
    quantization = original.get("quantization_config")
    if quantization:
        validate_quantization_config(quantization)
    if args.layers is None:
        if args.actor_only or args.engram_assets:
            parser.error("Compact profiles export both roles without Engram. Use --layers for legacy crops.")
        _compact(source, output, original, args.profile or "3l16e")
        return
    if not 1 <= args.layers < text["num_hidden_layers"]:
        parser.error("Select a nonempty, strictly shorter decoder prefix")
    if any(layer < args.layers for layer in text["engram_layer_ids"]) and not args.engram_assets:
        parser.error("Retained Engram layers require --engram-assets from this release")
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
