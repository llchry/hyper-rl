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
"""Legacy V4.1 A3 image fixes for the missing router and incorrect HcPre premix."""
from __future__ import annotations

import ast
import importlib.util
import os
from pathlib import Path
import re
from typing import Any, Callable

import torch


def topk_hash_softplus_sqrt(
    topk_weights: torch.Tensor, topk_indices: torch.Tensor, token_expert_indices: torch.Tensor | None,
    gating_output: torch.Tensor, renormalize: bool = False, routed_scaling_factor: float = 1.0,
    e_score_correction_bias: torch.Tensor | None = None, input_tokens: torch.Tensor | None = None,
    hash_indices_table: torch.Tensor | None = None, is_padding: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None, image_sentinel_lo: int = 0,
) -> None:
    """Apply bias only to expert selection and write the original scores."""
    del bias_vl, image_sentinel_lo  # The text-only router keeps the vLLM operator signature.
    logits = gating_output.float()
    scores = torch.where(logits > 20, logits, torch.log1p(torch.exp(-logits.abs())) + logits.clamp_min(0))
    scores = torch.nan_to_num(scores.sqrt(), nan=0.0)
    count = topk_weights.shape[-1]
    if hash_indices_table is not None:
        if input_tokens is None:
            raise ValueError("Hash routing requires token IDs")
        ids = hash_indices_table[input_tokens.long()][:, :count].long()
    else:
        selection = scores if e_score_correction_bias is None else scores + e_score_correction_bias.float()
        ids = selection.argsort(dim=-1, descending=True)[:, :count].sort(dim=-1).values
    weights = scores.gather(1, ids)
    if renormalize:
        total = weights.sum(-1, keepdim=True)
        weights = weights / torch.where(total > 0, total, torch.ones_like(total))
    if is_padding is not None:
        mask = is_padding.bool().view(-1, 1)
        ids = ids.masked_fill(mask, -1)
        weights = weights.masked_fill(mask, 0)
    topk_weights.copy_(weights * routed_scaling_factor)
    topk_indices.copy_(ids)
    if token_expert_indices is not None:
        token_expert_indices.copy_(ids)


def _torch_hc_pre(self, x, hc_fn, hc_scale, hc_base, pre_mix=None):
    """Load Hyper-Parallel only when the worker uses the PyTorch fallback."""
    sinkhorn_knopps = importlib.import_module("hyper_parallel.components.functional.sinkhorn").sinkhorn_knopps

    streams = x.float()
    flat = streams.flatten(1)
    normalized = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
    width = self.hc_mult
    logits = torch.nn.functional.linear(normalized, hc_fn.float())
    sizes = (width, width, width * width)
    pre, post, comb = (part * hc_scale[i] + bias for i, (part, bias) in
                       enumerate(zip(logits.split(sizes, -1), hc_base.split(sizes))))
    comb = sinkhorn_knopps(comb.reshape(-1, width, width), self.hc_sinkhorn_iters, self.hc_eps)
    # V4.1 collapses with the previous boundary's coefficients.
    hidden = x[:, 0].contiguous() if pre_mix is None else (streams * pre_mix.unsqueeze(-1)).sum(1).to(x.dtype)
    return hidden, 2 * post.sigmoid(), comb, pre.sigmoid() + self.hc_eps


def install_hc_pre(decoder: Any) -> None:
    """Use native chunks only on images with a corrected premix kernel."""
    mode = os.environ.get("DEEPSEEK_V41_HCPRE", "torch")
    if mode == "torch":
        decoder.hc_pre = _torch_hc_pre
        return
    if mode != "native32":
        raise ValueError("DEEPSEEK_V41_HCPRE must be torch or native32")

    native = decoder.hc_pre

    def chunked(self, x, hc_fn, hc_scale, hc_base, pre_mix=None):
        if len(x) <= 32:
            return native(self, x, hc_fn, hc_scale, hc_base, pre_mix)
        parts = []
        for start in range(0, len(x), 32):
            rows = slice(start, start + 32)
            mix = None if pre_mix is None else pre_mix[rows]
            parts.append(native(self, x[rows], hc_fn, hc_scale, hc_base, mix))
        return tuple(torch.cat(group, dim=0) for group in zip(*parts))

    decoder.hc_pre = chunked


def _patch_reload_fallback(path: Path) -> None:
    """Inspect the restored keys before reporting a missing layer in the private vLLM copy."""
    source = path.read_text(encoding="utf-8")
    pattern = (r"^            if info\.load_numel_total > 0:[^\n]*\n"
               r'                logger\.warning\("%s: Failed to load weights", layer\.__class__\.__name__\)\n'
               r"            _place_kernel_tensors\(layer, info\)$")
    replacement = """            _place_kernel_tensors(layer, info)
            if info.load_numel_total > 0:
                from hyper_rl.weight_sync.deepseek_v41_reload import is_restored_layer
                if not is_restored_layer(layer):
                    logger.warning("%s: Failed to load weights", layer.__class__.__name__)"""
    patched, count = re.subn(pattern, replacement, source, flags=re.MULTILINE)
    if count != 1:
        raise RuntimeError(f"Unexpected vLLM layerwise reload implementation in {path}")
    path.write_text(patched, encoding="utf-8")


def _shutdown_order(path: Path) -> None:
    """Cancel the vLLM 0.30 output handler before stopping its producer."""
    source = path.read_text()
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "AsyncLLM")
    body = next(n.body for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "shutdown")
    engine = next(i for i, n in enumerate(body) if "engine_core.shutdown(" in ast.unparse(n))
    cancel = next(i for i, n in enumerate(body) if "cancel_task_threadsafe(handler)" in ast.unparse(n))
    if cancel < engine:
        return
    if cancel != engine + 2 or not ast.unparse(body[engine + 1]).startswith("handler ="):
        raise ValueError("Unexpected AsyncLLM.shutdown implementation")
    lines = source.splitlines(keepends=True)
    start, end = body[engine].lineno - 1, body[engine].end_lineno
    stop = body[cancel].end_lineno
    lines[start:stop] = lines[end:stop] + lines[start:end]
    path.write_text("".join(lines))


def _package(name: str) -> Path:
    spec = importlib.util.find_spec(name)
    if not spec or not spec.origin or not spec.submodule_search_locations:
        raise ImportError(f"Image is missing package {name}")
    return Path(spec.origin).resolve().parent


def stage_compat(root: Path, view: Callable) -> None:
    """Apply the legacy A3 image fixes only to private copies."""
    if os.environ.get("DEEPSEEK_V41_HCPRE", "torch") not in ("torch", "native32"):
        raise ValueError("DEEPSEEK_V41_HCPRE must be torch or native32")
    engine, reload_path, ops = view(
        _package("vllm"), root / "vllm", "v1/engine/async_llm.py",
        "model_executor/model_loader/reload/layerwise.py", "_custom_ops.py")
    decoder, = view(_package("vllm_ascend"), root / "vllm_ascend", "models/deepseek_v41/model.py")
    _shutdown_order(engine)
    _patch_reload_fallback(reload_path)
    if "class DeepseekV41DecoderLayer(" not in decoder.read_text():
        raise RuntimeError("Expected vLLM-Ascend 0.30 with the V4.1 decoder")
    ops.write_text(ops.read_text()
                   + "\nfrom examples.gsm8k.scripts.deepseek_v41_compat import topk_hash_softplus_sqrt\n")
    decoder.write_text(decoder.read_text() + "\nfrom examples.gsm8k.scripts.deepseek_v41_compat import install_hc_pre\n"
                       "install_hc_pre(DeepseekV41DecoderLayer)\n")
