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
"""Read-only observations for RNG, Adam and mixed-precision layout. No torch import."""
from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch


def rng_event(events, name, step, read):
    """Record a digest without drawing from the live generator."""
    value = read()
    events.append(dict(event=name, step=step, sha256=value,
                       changed=bool(events and events[-1]["sha256"] != value)))


@contextmanager
def trace_loader(loader, mark):
    """Special method lookup uses the class. Trace only the selected training instance."""
    original = type(loader).__iter__

    def traced(instance):
        if instance is not loader:
            return original(instance)
        mark("iter.before")
        result = original(instance)
        mark("iter.after")
        return result

    with patch.object(type(loader), "__iter__", traced):
        yield


def _local(tensor):
    return getattr(tensor, "_local_tensor", tensor)


def _counter(value):
    if value is None:
        return None
    value = float(_local(value))
    return int(value) if value.is_integer() and value >= 0 else None


def adam_snapshot(optimizer, inspect_moment):
    """Inspect initialized local state via get, never materialize empty optimizer slots."""
    counts = {}
    pairs = 0
    incomplete = 0
    active = False
    finite = True
    for index, leaf in enumerate(optimizer.chained_optimizers):
        for group_id, group in enumerate(leaf.param_groups):
            key = f"{index}.{group_id}"
            group_step = _counter(group.get("step"))
            if group_step is not None:
                counts[key] = group_step
            for position, param in enumerate(group["params"]):
                state = leaf.state.get(param, {})
                if "exp_avg" not in state and "exp_avg_sq" not in state:
                    continue
                if "exp_avg" not in state or "exp_avg_sq" not in state:
                    incomplete += 1
                    continue
                step = _counter(state.get("step"))
                if step is not None:
                    counts[f"{key}.{position}"] = step
                elif group_step is None:
                    incomplete += 1
                pairs += 1
                if inspect_moment and not active:
                    # One finite nonzero local witness suffices. Do not scan every large shard.
                    for name in ("exp_avg", "exp_avg_sq"):
                        value = _local(state[name]).detach()
                        finite &= bool(value.isfinite().all().item())
                        if name == "exp_avg":
                            active = bool(value.ne(0).any().item())
    return dict(counts=counts, pairs=pairs, incomplete=incomplete, active=active, finite=finite)


def adam_progress(before, after, *, fresh):
    """Distinguish missing evidence from a frozen, reset or skipped counter."""
    if not after["finite"]:
        return "nonfinite"
    if before["incomplete"] or after["incomplete"] or not after["pairs"] or not after["counts"]:
        return "unknown"
    if not fresh and (not before["counts"] or not before["pairs"]):
        return "unknown"
    if not before["counts"].keys() <= after["counts"].keys():
        return "lost"
    for name, value in after["counts"].items():
        if name not in before["counts"] and not fresh:
            return "unknown"
        if value != before["counts"].get(name, 0) + 1:
            return "counter_mismatch"
    return "advanced" if after["active"] else "zero_moment"


def fp32_layout(actor, exported, describe):
    """Compare local optimizer ownership against the actual runtime checkpoint payload."""
    opt = actor.optimizer
    params = {name: p for name, p in actor.actor_model.named_parameters() if p.requires_grad}
    owned = {id(p): p for leaf in opt.chained_optimizers for g in leaf.param_groups for p in g["params"]}
    mapping = getattr(opt, "_main_param_by_fqn", None)
    if not mapping:
        by_model = getattr(opt, "optimizer_param_by_model_param", {})
        mapping = {}
        for name, param in params.items():
            main = by_model.get(param, getattr(param, "main_param", None))
            if main is not None and main is not param:
                mapping[name] = main
    saved = exported.get("_mixed_precision_optimizer", {}).get("fp32_from_fp16_params", {})
    direct = {n for n, p in params.items() if id(p) in owned and str(p.dtype) == "torch.float32"}
    valid = {}
    invalid = []
    for name, main in mapping.items():
        model = params.get(name)
        if model is None or id(main) not in owned or str(main.dtype) != "torch.float32":
            invalid.append(name)
            continue
        left, right = _local(model), _local(main)
        if left is right or not right.numel() or (
                left.numel() and left.device == right.device
                and left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()):
            invalid.append(name)
            continue
        valid[name] = dict(model_dtype=str(model.dtype), main_shape=list(right.shape),
                           matches=name in saved and describe(main) == describe(saved[name]))
    unresolved = sorted(set(params) - direct - set(valid))
    return dict(model_dtypes=dict(Counter(str(p.dtype) for p in params.values())),
                optimizer_dtypes=dict(Counter(str(p.dtype) for p in owned.values())),
                direct=len(direct), independent=len(valid), exported=len(saved), bindings=valid,
                invalid=invalid, unresolved=unresolved, extra=sorted(set(saved) - set(mapping)),
                native_only=bool(params) and len(direct) == len(params) == len(owned) and not mapping and not saved)
