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
"""TC04-G and I. Preserve the model forward and keep auxiliary exchanges out of traffic evidence."""

from contextlib import ExitStack
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as functional

from hyper_parallel.components.modules.moe.router import routing_scores
from hyper_parallel.distributed.expert_parallel import experts as hp
from .st_evidence import require


def transport(ids, group, rank):
    """Send unique source/slot markers through HP on the real routes and test the inverse Jacobian."""
    slots = ids.numel()
    tokens = torch.arange(ids.size(0), device=ids.device)
    markers = (tokens[:, None] % 128).expand(-1, 32).contiguous().to(torch.bfloat16)
    markers[:, 1] = (tokens // 128).to(torch.bfloat16)
    order = torch.arange(slots, device=ids.device, dtype=torch.float32)
    tags = torch.stack((order, torch.full_like(order, rank), ids.flatten().float()), 1).requires_grad_()
    plan = hp._prepare_ep_dispatch(
        markers, ids, torch.ones_like(ids, dtype=torch.float32),
        local_expert_count=2, ep_size=group.size(), ep_group=group,
        use_fused_moe_token_permute_and_unpermute=True,
    )
    positions = plan.dispatch_order // ids.size(1)
    checks = {"permute": torch.equal(plan.states, markers[positions]),
              "bijection": torch.equal(plan.dispatch_order.sort().values, order.long())}

    def scale(received, local):
        sources = torch.arange(group.size()).repeat_interleave(torch.tensor(plan.receive_counts))
        checks["owner"] = bool(((local >= 0) & (local < 2)).all())
        checks["source"] = torch.equal(received[:, 1].cpu(), sources.float())
        checks["expert"] = torch.equal(received[:, 2], (local + 2 * rank).float())
        return received * (local + 2 * rank + 1).float()[:, None]

    result = hp._run_ep_local_experts(
        SimpleNamespace(experts=scale), tags[plan.dispatch_order], plan.expert_indices,
        plan.send_counts, plan.receive_counts, group, 2 * rank,
    )
    restored = result[plan.dispatch_order.argsort()]
    seed = (order + 1)[:, None].expand_as(restored).contiguous()
    gradient, = torch.autograd.grad(restored, tags, seed)
    factor = (ids.flatten() + 1).float()[:, None]
    checks["returned"] = torch.equal(restored, tags.detach() * factor)
    checks["gradient"] = torch.equal(gradient, seed * factor)
    return dict(slots=slots, exact=all(checks.values()), checks=checks, sent=plan.send_counts,
                received=plan.receive_counts)


def _tap(original, row, degree):
    """Capture the two actual linear calls per eager expert without replaying matrix multiplication."""
    def compute(states, ids, *args, **kwargs):
        calls = []
        linear, sort = functional.linear, hp._argsort_keys

        def project(x, weight, *a, **kw):
            out = linear(x, weight, *a, **kw)
            calls.append((x.detach().cpu(), out.detach().cpu()))
            return out

        def ordered(keys, *, bound):
            index = sort(keys, bound=bound)
            row["order"] = index.cpu()
            return index

        with ExitStack() as scope:
            scope.enter_context(patch.object(functional, "linear", project))
            if degree > 1:
                scope.enter_context(patch.object(hp, "_argsort_keys", ordered))
            output = original(states, ids, *args, **kwargs)
        if degree == 1:
            # HF eager iterates experts first, then top-k position, then token.
            cpu = ids.cpu()
            expert, slot, token = functional.one_hot(cpu.long(), 16).permute(2, 1, 0).nonzero().unbind(1)
            row["order"] = token * ids.size(1) + slot
            count = expert.unique().numel()
            row["routed"] = output.detach().cpu()
        else:
            count = 2
        require(len(calls) == 2 * count and "order" in row,
                "G requires eager packed gate/up and down linear calls. Disable grouped/fused expert kernels.")
        row["projections"] = {
            key: torch.cat([pair[pos] for pair in calls[start::2]])[row["order"].argsort()]
            for key, start, pos in (("input", 0, 0), ("gate_up", 0, 1), ("activation", 1, 0), ("down", 1, 1))
        }
        return output

    return compute


def trace_experts(stack, model, degree):
    """Install taps for the initial forward only, outside checkpoint recomputation."""
    records = {}
    blocks = {}

    def margin(row):
        @torch.no_grad()
        def capture(gate, _args, out):
            scores = routing_scores(out[0], gate.scoring_func)
            if getattr(gate, "bias", None) is not None:
                scores = scores + gate.bias.float()
            top = scores.topk(7).values
            row["margin"] = (top[:, 5] - top[:, 6]).cpu()
        return capture

    def shared(row):
        def capture(_module, _args, out):
            row["shared"] = out.detach().cpu()
        return capture

    for name, block in model.named_modules():
        if name.endswith(".mlp") and hasattr(block, "shared_experts"):
            row = records[name] = {}
            blocks[block] = row
            stack.enter_context(block.gate.register_forward_hook(margin(row)))
            stack.enter_context(block.shared_experts.register_forward_hook(shared(row)))
            experts = block.experts
            stack.enter_context(patch.object(experts, "forward", _tap(experts.forward, row, degree)))
    require(len(records) == 3, "Missing TC04-G layers")
    if degree == 8:
        adapter = import_module("hyper_parallel.models.deepseek_v41.adapter.distributed.moe_engram_expert_parallel")
        original, prepare = adapter.ep_routed_forward, hp._prepare_ep_dispatch

        def routed(module, states, **kwargs):
            row = blocks[module]

            def observe(*args, **kw):
                plan = prepare(*args, **kw)
                row.update(send=plan.send_counts, recv=plan.receive_counts, inverse=plan.dispatch_order.cpu().argsort())
                return plan

            with patch.object(hp, "_prepare_ep_dispatch", observe):
                output = original(module, states, **kwargs)
            row["routed"] = output.detach().cpu()
            return output

        stack.enter_context(patch.object(adapter, "ep_routed_forward", routed))
    return records


def _delta(base, value):
    require(base.shape == value.shape and base.dtype == value.dtype, "Expert trace shape/dtype mismatch")
    diff = (value.float() - base.float()).abs()
    require(bool(torch.isfinite(diff).all()), "Nonfinite expert trace")
    changed = diff.flatten(1).amax(1).nonzero().flatten()
    return dict(max_abs=float(diff.max()), relative_l2=float(diff.norm() / base.float().norm().clamp_min(1e-15)),
                first_row=int(changed[0]) if changed.numel() else None, shape=list(value.shape), dtype=str(value.dtype))


def compare_slots(base, candidate):
    """Match global expert IDs within each source token, reporting unmatched routes separately."""
    experts = {}
    matched = 0
    for expert in range(16):
        left, right = (record["ids"] == expert for record in (base, candidate))
        tokens = (left.any(1) & right.any(1)).nonzero().flatten()
        if not tokens.numel():
            continue
        matched += tokens.numel()
        indices = [tokens * mask.size(1) + mask[tokens].long().argmax(1) for mask in (left, right)]
        stats = {}
        for stage in ("input", "gate_up", "activation", "down", "weighted"):
            delta = _delta(base[stage][indices[0]], candidate[stage][indices[1]])
            first = delta.pop("first_row")
            delta["first_token"] = None if first is None else int(tokens[first])
            stats[stage] = delta
        experts[str(expert)] = dict(rows=len(tokens), stages=stats,
                                    first_difference=next((k for k, v in stats.items() if v["max_abs"]), None))
    changed = (base["ids"].sort(1).values != candidate["ids"].sort(1).values).any(1)
    margins = [{"token": i, "ep1": float(base["margin"][i]), "ep8": float(candidate["margin"][i])}
               for i in changed.nonzero().flatten().tolist()]
    return dict(changed_margins=margins, matched=matched, unmatched=base["ids"].numel() - matched, experts=experts,
                **{key: _delta(base[key], candidate[key]) for key in ("routed", "shared", "merged")})


def finish_trace(records, root, rank, group, device):
    """Invert the real dispatch permutation for each captured projection and compare on its source rank."""
    result = {}
    for name in sorted(records):
        row = records[name]
        for key, value in row.pop("projections").items():
            if group is not None:
                value = hp.ep_all_to_all(value.to(device).contiguous(), row["recv"], row["send"], group)
                value = value.cpu()[row["inverse"]]
            row[key] = value
        row["routed"] = row["routed"].reshape(row["ids"].size(0), -1)
        row["weighted"] = row["down"].float() * row.pop("weights").float().reshape(-1, 1)
    for name, row in records.items():
        path = root / f"slots-{rank}-{name}.pt"
        if group is None:
            torch.save(row, path)
        else:
            result[name] = compare_slots(torch.load(path, weights_only=True, map_location="cpu"), row)
    return result
