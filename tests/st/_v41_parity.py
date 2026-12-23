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
"""Deterministic teacher-forced EP parity without rollout, reward noise or optimizer steps."""

from contextlib import ExitStack
from copy import deepcopy
import hashlib
from pathlib import Path

import torch
import torch.distributed as dist

from hyper_parallel import hsdp_sync_stream
from hyper_rl.trainer.distributed import run_synchronized
from .deepseek_v41_ep import parity_pair, require, save_json
from ._v41_diagnostics import install_diagnostic
from .st_evidence import read_json
from ._v41_probes import finish_trace, trace_experts, transport


def _compare_tensor(tensor, path, reference):
    """Stream FP32 chunks to avoid keeping two complete gradients in memory."""
    error_sq = norm_sq = maximum = actual_sq = 0.0
    with path.open("wb" if reference else "rb") as stream:
        for chunk in tensor.detach().view(-1).split(2 ** 22):
            actual = chunk.cpu().float()
            require(bool(torch.isfinite(actual).all()), f"Nonfinite gradient in {path}")
            actual_sq += float(actual.square().sum(dtype=torch.float64))
            if reference:
                actual.numpy().tofile(stream)
                continue
            expected = torch.frombuffer(bytearray(stream.read(4 * actual.numel())), dtype=torch.float32)
            require(expected.shape == actual.shape, f"Truncated reference in {path}")
            diff = actual - expected
            maximum = max(maximum, float(diff.abs().max()))
            error_sq += float(diff.square().sum(dtype=torch.float64))
            norm_sq += float(expected.square().sum(dtype=torch.float64))
        if not reference:
            require(not stream.read(1), f"Extra reference data in {path}")
    return {"norm": actual_sq ** 0.5, "max_abs": maximum, "relative_l2": (error_sq / max(norm_sq, 1e-30)) ** 0.5}


def _gradients(model, folder: Path, reference: bool, reference_dir="ep1"):
    """Restore global parameter order with DTensor before comparing all populated gradients."""
    hsdp_sync_stream()
    params = sorted((name, p) for name, p in model.named_parameters() if p.requires_grad)
    # Match HP mixed precision before clipping, without preparing or stepping the optimizer.
    sources = {name: "main_grad" if getattr(p, "main_grad", None) is not None
               else "grad" if p.grad is not None else None for name, p in params}
    signature = {name: list(p.shape) if sources[name] else None for name, p in params}
    signatures = [None] * dist.get_world_size()
    dist.all_gather_object(signatures, signature)
    require(all(entry == signature for entry in signatures), "Gradient names or global shapes differ across ranks")
    def report_sources():
        if dist.get_rank() == 0:
            save_json(folder / "gradient_sources.json", sources)
            fields = list(sources.values())
            print(f"DS_EP_GRADS trainable={len(params)} main_grad={fields.count('main_grad')} "
                  f"grad={fields.count('grad')}", flush=True)

    run_synchronized("record gradient sources", report_sources)
    require(any(sources.values()), f"No main_grad or grad after backward for {len(params)} trainable parameters")
    root = folder.parent / reference_dir
    if not reference:
        require(read_json(root / "parameters.json") == signature, "EP1/EP8 parameter or gradient coverage mismatch")
    results = {}
    for index, (name, parameter) in enumerate(params):
        source = sources[name]
        if source is None:
            continue
        grad = getattr(parameter, source)
        full = grad.full_tensor() if hasattr(grad, "full_tensor") else grad

        def record(value=full, key=name, number=index):
            require(list(value.shape) == signature[key], f"Local gradient remained sharded for {key}")
            if dist.get_rank() == 0:
                results[key] = _compare_tensor(value.contiguous(), root / f"gradient-{number}.bin", reference)

        run_synchronized("gradient comparison " + name, record)
        del record, full
    if dist.get_rank() == 0:
        save_json(folder / "parameters.json", signature)
        save_json(folder / "gradients.json", results)


def _backward_with_route_counts(loss, report):
    """Keep first-pass routes separate from expert forwards replayed by checkpointing."""
    layers = report["layers"]
    first = {name: (stats["calls"], stats["rows"]) for name, stats in layers.items()}
    loss.backward()
    for name, stats in layers.items():
        calls, rows = first[name]
        stats.update(recompute_calls=stats["calls"] - calls, recompute_rows=stats["rows"] - rows,
                     calls=calls, rows=rows)


def _trace_moe(model, stack):
    """Capture only the initial forward, before checkpoint replay or backward."""
    traces = {}

    def hooks(layer):
        def gate(_module, inputs, output):
            scores, weights, ids = output
            layer.update(inputs=inputs[0].detach(), scores=scores.detach(),
                         weights=weights.detach(), ids=ids.detach())

        def mlp(_module, _inputs, output):
            layer["outputs"] = output.detach()

        return gate, mlp

    for name, module in model.named_modules():
        if name.split(".")[-1] == "mlp" and hasattr(module, "shared_experts"):
            traces[name] = {}
            gate, mlp = hooks(traces[name])
            stack.enter_context(module.gate.register_forward_hook(gate))
            stack.enter_context(module.register_forward_hook(mlp))
    return traces


def _moe_deltas(traces, folder, rank, reference, reference_dir="ep1", replay=False):
    """Compare routed sets independent of top-k ordering and align weights by expert ID."""
    result = {}
    for name, tensors in traces.items():
        require(set(tensors) == {"inputs", "scores", "weights", "ids", "outputs"}, f"Missing MoE trace {name}")
        local = {k: (v.to_local() if hasattr(v, "to_local") else v).cpu() for k, v in tensors.items()}
        raw_ids = local.pop("ids")
        ids, order = raw_ids.sort(dim=-1)
        local["weights"] = local["weights"].gather(-1, order)
        prefix = folder.parent / reference_dir / f"moe-{rank}-{name}"
        path = Path(f"{prefix}-ids.json")
        metrics = {key: _compare_tensor(value.contiguous(), Path(f"{prefix}-{key}.bin"), reference)
                   for key, value in local.items()}
        if reference:
            save_json(path, ids.tolist())
            if replay:
                save_json(Path(f"{prefix}-replay.json"), raw_ids.tolist())
            result[name] = {"reference": True}
            continue
        expected = torch.tensor(read_json(path), dtype=ids.dtype)
        require(ids.shape == expected.shape, f"Router shape changed at {name}")
        changed = (expected != ids).any(dim=-1).reshape(-1).nonzero().flatten().tolist()
        result[name] = dict(metrics, changed_tokens=len(changed), first_changed=changed[0] if changed else None)
    return result


def parity(trainer, report, folder, case="a"):
    """Use identical next-token targets, one sequence per rank and a fixed mean NLL."""
    trainer.residency.move(offload=False)
    actor = trainer.actor
    model = actor.actor_model
    model.eval()
    model.zero_grad(set_to_none=True)
    actor._set_gradient_sync(True)
    batch = next(iter(trainer.train_dataloader))
    ids, mask = batch["input_ids"], batch["attention_mask"]
    require(ids.shape[0] == 1 and ids.shape[1] > 1 and bool(mask.all()), "Expected one unpadded prompt")
    digest = hashlib.sha256(ids.cpu().numpy().tobytes() + mask.cpu().numpy().tobytes()).hexdigest()
    pair = dict(parity_pair(case))
    reference_dir = next(iter(pair))
    reference = folder.name == reference_dir
    require(pair.get(folder.name) == report["ep"], "Unexpected TC04 case directory or EP degree")
    report.update(parity_case=case, diagnostic_calls=0)
    if not reference:
        def verify_input():
            baseline = read_json(folder.parent / reference_dir / f"rank{report['rank']}.json")
            require(baseline["input_sha256"] == digest, "Changed TC04 input before forward")

        run_synchronized("verify diagnostic inputs", verify_input)
    captured = []

    def capture(_module, _inputs, outputs):
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
        captured.append(logits.detach())

    with ExitStack() as diagnostic:
        run_synchronized("install TC04 controls", lambda: install_diagnostic(
            diagnostic, model, report, folder.parent / reference_dir, ids.shape[1], trainer.device))
        with ExitStack() as stack:
            stack.enter_context(model.register_forward_hook(capture))
            traces = _trace_moe(model, stack)
            records = trace_experts(stack, model, report["ep"]) if case == "g" else {}
            values = actor.sequence_log_probs(ids.to(trainer.device), mask.to(trainer.device))[0].float()
        report["forward_diagnostic_calls"] = report["diagnostic_calls"]
        report["forward_aligned"] = report.get("aligned_calls", 0)
        report["forward_replays"] = report.get("replays", 0)
        loss = -values.mean()
        _backward_with_route_counts(loss, report)
    require(len(captured) == 1 and captured[0].shape[:2] == ids.shape, "Missing dense vocabulary logits")
    path = folder.parent / reference_dir / f"logits-{report['rank']}.bin"
    report["logit_shape"] = list(captured[0].shape)
    report["logits"] = run_synchronized(
        "logit comparison", lambda: _compare_tensor(captured[0].contiguous(), path, reference)
    )
    captured.clear()
    report["moe"] = run_synchronized(
        "MoE comparison", lambda: _moe_deltas(
            traces, folder, report["rank"], reference, reference_dir, case in ("c", "f"))
    )
    routes = {}
    if case in ("g", "i"):
        for name, layer in traces.items():
            routes[name] = layer["ids"].cpu()
            if case == "g":
                records[name].update(ids=routes[name], weights=layer["weights"].cpu(),
                                     merged=layer["outputs"].cpu())
    traces.clear()
    report.update(input_sha256=digest, tokens=ids.shape[1], log_probs=values.detach().cpu().tolist(),
                  nll=float(loss.detach()), steps=1)
    _gradients(model, folder, reference, reference_dir)
    if case in ("g", "i"):
        # Auxiliary transfers must never satisfy a missing model traffic check.
        traffic = deepcopy(report.get("traffic"))
        group = None if reference else trainer.parallel_dims.fsdp_moe_mesh.get_group("ep")
        if case == "g":
            report["expert_trace"] = finish_trace(records, folder.parent / reference_dir,
                                                  report["rank"], group, trainer.device)
        elif group is not None:
            report["transport"] = {name: transport(ids.to(trainer.device), group, report["ep_rank"])
                                   for name, ids in routes.items()}
        if traffic is not None:
            report["traffic"] = traffic
