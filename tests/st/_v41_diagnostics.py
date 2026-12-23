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
"""Scoped TC04 controls. Never loaded by training or rollout workers."""

from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from hyper_parallel.components.modules.moe.router import routing_scores
from hyper_parallel.distributed.expert_parallel import experts as hp_experts
from .st_evidence import read_json, require


def _replay(ids, report):
    """Keep EP8's differentiable scores and replace only the discrete choice."""
    def gate_hook(gate, _inputs, output):
        logits, _, natural = output
        require(ids.shape == natural.shape, "EP1 routing shape mismatch")
        scores = routing_scores(logits, gate.scoring_func)
        weights = scores.gather(1, ids)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        key = "replays" if report.get("parity_case") == "f" else "diagnostic_calls"
        report[key] = report.get(key, 0) + 1
        return logits, weights * gate.routed_scaling_factor, ids

    return gate_hook


def _combine(slots, ids, weights):
    """Multiply and accumulate in ascending global expert order, then cast once."""
    require(slots.shape[:2] == ids.shape == weights.shape, "Invalid token/expert slot alignment")
    order = ids.argsort(dim=1)
    rows = torch.arange(ids.shape[0], device=ids.device)
    result = None
    for col in order.unbind(dim=1):
        term = slots[rows, col].float() * weights[rows, col].float().unsqueeze(-1)
        result = term if result is None else result + term
    return result.to(slots.dtype)


def _local_fp32(original, report):
    """Reuse EP1 projections with one unit-weight expert per expanded token slot."""
    def compute(states, ids, weights):
        repeated = states.repeat_interleave(ids.shape[1], dim=0)
        slots = original(repeated, ids.reshape(-1, 1), torch.ones_like(weights).reshape(-1, 1))
        report["diagnostic_calls"] += 1
        return _combine(slots.reshape(*ids.shape, -1), ids, weights)

    return compute


def _distributed_fp32(module, states, router_fn, ep_group):
    """Keep the HP dispatcher, two real EP exchanges and local expert implementation."""
    require(hp_experts._resolve_capacity_factor(module) is None, "FP32 control requires dropless routing")
    ids, weights = router_fn(module, states)
    count = module.experts.local_expert_count
    plan = hp_experts._prepare_ep_dispatch(
        states, ids, weights, local_expert_count=count, ep_size=ep_group.size(), ep_group=ep_group,
        use_fused_moe_token_permute_and_unpermute=True,
    )
    outputs = hp_experts._run_ep_local_experts(
        module, plan.states, plan.expert_indices, plan.send_counts, plan.receive_counts,
        ep_group, dist.get_rank(group=ep_group) * count,
    )
    # dispatch_order maps a dispatched row to its original flattened token/top-k slot.
    slots = outputs[plan.dispatch_order.argsort()].reshape(*ids.shape, -1)
    return _combine(slots, ids, weights).view_as(states)


def _ep_control(original, report):
    """Switch only the V4.1 adapter's routed branch inside this worker."""
    def compute(module, hidden_states, *, router_fn, ep_group):
        if report["parity_case"] == "d":
            routed = original(module, hidden_states, router_fn=router_fn, ep_group=ep_group,
                              use_fused_moe_token_permute_and_unpermute=False)
        else:
            routed = _distributed_fp32(module, hidden_states, router_fn, ep_group)
        report["diagnostic_calls"] += 1
        return routed

    return compute


def _aligned(experts, degree, report):
    """Run HP eager local SwiGLU inside each original FSDP module call, retaining E aggregation."""
    def compute(states, ids, weights=None):
        if degree == 8:
            report["aligned_calls"] = report.get("aligned_calls", 0) + 1
            return hp_experts._local_swiglu_expert_forward(experts, states, ids)
        rows = states.repeat_interleave(ids.shape[1], dim=0)
        slots = hp_experts._local_swiglu_expert_forward(experts, rows, ids.flatten())
        report["diagnostic_calls"] += 1
        return _combine(slots.reshape(*ids.shape, -1), ids, weights)

    return compute


def install_diagnostic(stack: ExitStack, model: torch.nn.Module, report: dict, root: Path,
                       tokens: int, device: torch.device) -> None:
    """Keep test-only changes active through activation replay and restore on every exit."""
    case, degree = report["parity_case"], report["ep"]
    if case in ("a", "b1", "b8", "g", "i") or (case in ("c", "d") and degree == 1):
        return
    blocks = {name: mod for name, mod in model.named_modules()
              if name.split(".")[-1] == "mlp" and hasattr(mod, "shared_experts")}
    require(len(blocks) == 3, "Expected three Flash MoE blocks")
    if case in ("c", "f") and degree == 8:
        for name, block in blocks.items():
            path = root / f"moe-{report['rank']}-{name}-replay.json"
            ids = torch.tensor(read_json(path))
            require(ids.dtype == torch.long and ids.shape == (tokens, 6), f"Invalid replay shape in {path}")
            ordered = ids.sort(dim=-1).values
            require(bool((ordered[:, 1:] > ordered[:, :-1]).all()) and ids.min() >= 0 and ids.max() < 16,
                    f"Invalid replay IDs in {path}")
            stack.enter_context(block.gate.register_forward_hook(_replay(ids.to(device), report)))
        if case == "c":
            return
    if case == "h":
        for block in blocks.values():
            experts = block.experts
            require(experts.limit > 0, "H requires V4.1 clamped SwiGLU")
            for attr, value in (("_ep_apply_gate", experts._apply_gate), ("_ep_use_grouped_gemm", False),
                                ("local_expert_count", 16 // degree)):
                stack.enter_context(patch.object(experts, attr, value, create=True))
            stack.enter_context(patch.object(experts, "forward", _aligned(experts, degree, report)))
    if case in ("e", "f") and degree == 1:
        for block in blocks.values():
            experts = block.experts
            stack.enter_context(patch.object(experts, "forward", _local_fp32(experts.forward, report)))
    elif degree == 8:
        require(case in ("d", "e", "f", "h") and degree == 8, "Invalid EP control")
        adapter = import_module("hyper_parallel.models.deepseek_v41.adapter.distributed.moe_engram_expert_parallel")
        stack.enter_context(patch.object(adapter, "ep_routed_forward", _ep_control(adapter.ep_routed_forward, report)))
