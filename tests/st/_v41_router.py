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
"""Observe the actual V4.1 factory at construction time in a private test overlay."""
import ast
import json
import os
from pathlib import Path
import sys

_PACKAGE = "vllm.model_executor.layers.fused_moe"
_PATCH = "vllm_ascend.patch.platform.patch_fused_moe"


def stage(work, output, mode, runtime):
    """Instrument exactly one constructor in a private copy, leaving site-packages untouched."""
    source = runtime.deepseek_v41_compat._package("vllm_ascend")
    path, = runtime._view(source, work / "vllm_ascend", "models/deepseek_v41/model.py")
    text = path.read_text(encoding="utf-8")
    matches = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Assign)
               and len(n.targets) == 1 and ast.unparse(n.targets[0]) == "self.experts"
               and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == "FusedMoEFactory"]
    if len(matches) != 1:
        raise ValueError(f"Expected one V4.1 FusedMoEFactory constructor, found {len(matches)}")
    node = matches[0]
    lines = text.splitlines(keepends=True)
    line = lines[node.lineno - 1]
    if not line.strip().startswith("self.experts = FusedMoEFactory("):
        raise ValueError("Unexpected V4.1 factory syntax")
    indent = line[:node.col_offset]
    lines[node.lineno - 1] = (
        f"{indent}from tests.st._v41_router import build_experts as _rl_build_experts\n"
        f"{indent}self.experts = _rl_build_experts(FusedMoEFactory, {mode!r}, {str(output)!r},\n"
        + line.split("FusedMoEFactory(", 1)[1]
    )
    patched = "".join(lines)
    compile(patched, str(path), "exec")
    path.write_text(patched, encoding="utf-8")


def _name(obj):
    if obj is None:
        return None
    name = getattr(obj, "__qualname__", type(obj).__name__)
    return f"{getattr(obj, '__module__', '?')}.{name}"


def _record(directory, row):
    line = json.dumps(row, sort_keys=True)
    with (Path(directory) / f"router-{os.getpid()}.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(f"DS_ROUTER {line}", flush=True)


def build_experts(bound, mode, directory, /, *args, **kwargs):
    """Forward all original arguments. Never replace an unknown third-party binding."""
    import torch

    package = getattr(sys.modules.get(_PACKAGE), "FusedMoEFactory", None)
    layer = getattr(sys.modules.get(_PACKAGE + ".layer"), "FusedMoEFactory", None)
    patch = sys.modules.get(_PATCH)
    ascend = getattr(patch, "_ascend_FusedMoE", None)
    original = getattr(patch, "_original_FusedMoE", None)
    ready = ascend is not None and package is layer is ascend
    stale = ready and bound is original and bound is not ascend
    registered = hasattr(torch.ops._C_ascend, "moe_gating_top_k_hash")
    repair = mode == "repair" and stale
    row = dict(pid=os.getpid(), mode=mode, bound=_name(bound), package=_name(package), layer=_name(layer),
               ascend_ready=ready, stale=stale, op_registered=registered, repair_requested=repair,
               prefix=kwargs.get("prefix"), top_k=kwargs.get("top_k"), scoring=kwargs.get("scoring_func"),
               renormalize=kwargs.get("renormalize"), scale=kwargs.get("routed_scaling_factor"))
    _record(directory, dict(row, event="binding"))
    if mode == "repair":
        if not ready or not (stale or bound is ascend):
            raise RuntimeError("Unknown or inactive Ascend factory. See DS_ROUTER before retrying.")
        if not registered or row["scoring"] != "sqrtsoftplus":
            raise RuntimeError("Expected registered Ascend hash operator and sqrtsoftplus routing")
    runner = (ascend if repair else bound)(*args, **kwargs)
    router = getattr(runner, "router", None)
    actual = {key: getattr(router, key, None) for key in
              ("scoring_func", "top_k", "renormalize", "routed_scaling_factor")}
    _record(directory, dict(row, event="constructed", router=_name(type(router)), repaired=repair, effective=actual))
    if mode == "repair":
        for key in ("top_k", "renormalize", "scoring_func"):
            if actual[key] is not None and actual[key] != kwargs.get(key):
                raise RuntimeError(f"Ascend router changed {key}. See DS_ROUTER")
    if mode == "repair" and (type(router).__name__ != "AscendFusedTopKRouter"
                             or not type(router).__module__.startswith("vllm_ascend.")):
        raise RuntimeError("Expected AscendFusedTopKRouter. See DS_ROUTER for actual router.")
    return runner


def verify_evidence(output, mode, workers, layers):
    """Reject ignored overlays and report how many constructors actually changed."""
    if mode == "off":
        return {}
    rows = []
    for path in output.glob("router-*.jsonl"):
        rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    built = [r for r in rows if r["event"] == "constructed" and r["mode"] == mode]
    pids = {r["pid"] for r in built}
    if len(pids) < workers or any(len({r["prefix"] for r in built if r["pid"] == pid}) < layers for pid in pids):
        raise RuntimeError("Incomplete DS_ROUTER evidence. Check worker imports and router-*.jsonl")
    return dict(router_mode=mode, router_workers=len(pids), repaired_layers=sum(r["repaired"] for r in built),
                router_classes=sorted({r["router"] for r in built}))
