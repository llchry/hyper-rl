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
"""CPU checks for the opt-in V4.1 Worker factory probe."""
from types import SimpleNamespace
import sys

import pytest
import torch

from tests.st import _v41_router as probe


@pytest.mark.parametrize("mode,stale", [("observe", True), ("repair", True), ("repair", False)])
def test_worker_factory(tmp_path, monkeypatch, mode, stale):
    """Only the verified stale binding changes. Preserve the gate and all routing arguments."""
    calls = []
    router = type("AscendFusedTopKRouter", (), {"__module__": "vllm_ascend.router"})

    def original(**kwargs):
        calls.append(("original", kwargs))
        return SimpleNamespace(router=object())

    def ascend(**kwargs):
        calls.append(("ascend", kwargs))
        return SimpleNamespace(router=router())

    for name in (probe._PACKAGE, probe._PACKAGE + ".layer"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(FusedMoEFactory=ascend))
    monkeypatch.setitem(sys.modules, probe._PATCH, SimpleNamespace(_ascend_FusedMoE=ascend, _original_FusedMoE=original))
    monkeypatch.setattr(torch.ops, "_C_ascend", SimpleNamespace(moe_gating_top_k_hash=object()))
    options = dict(prefix="layer0", gate=object(), top_k=6, scoring_func="sqrtsoftplus", renormalize=True,
                   routed_scaling_factor=1.5)
    probe.build_experts(original if stale else ascend, mode, tmp_path, **options)
    assert calls == [("ascend" if mode == "repair" else "original", options)]
    assert probe.verify_evidence(tmp_path, mode, 1, 1)["repaired_layers"] == int(stale and mode == "repair")
    with pytest.raises(RuntimeError, match="Incomplete"):
        probe.verify_evidence(tmp_path, mode, 2, 1)
    with pytest.raises(RuntimeError, match="Unknown"):
        probe.build_experts(lambda: None, "repair", tmp_path, **options)
    monkeypatch.setattr(torch.ops, "_C_ascend", SimpleNamespace())
    with pytest.raises(RuntimeError, match="registered"):
        probe.build_experts(original, "repair", tmp_path, **options)


def test_overlay(tmp_path):
    """Use a copy and reject unknown call sites before invoking any model code."""
    import shutil

    src = tmp_path / "model.py"
    code = "class MoE:\n    def __init__(self):\n        self.experts = FusedMoEFactory(top_k=6)\n"
    src.write_text(code)

    def view(source, target, name):
        return (shutil.copyfile(source, target),)

    runtime = SimpleNamespace(_view=view, deepseek_v41_compat=SimpleNamespace(_package=lambda _: src))
    probe.stage(tmp_path, tmp_path, "observe", runtime)
    assert src.read_text() == code
    assert "_rl_build_experts(FusedMoEFactory" in (tmp_path / "vllm_ascend").read_text()
    src.write_text("class MoE: pass")
    with pytest.raises(ValueError, match="Expected one"):
        probe.stage(tmp_path, tmp_path, "repair", runtime)
