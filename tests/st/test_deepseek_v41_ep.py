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
"""Opt-in Ascend system tests for a real V4.1 layer prefix with all routed experts."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from uuid import uuid4

import pytest
import yaml

from tests.common.mark_utils import arg_mark
from .deepseek_v41_ep import (
    CASE, PARITY_PAIRS, check_parity, compare, parity_pair, preflight, recipe, require, save_json,
    validate_ranks, validate_training,
)
from .st_cases import REPO_ROOT
from .st_runtime import available_port, execute

pytestmark = pytest.mark.skipif(os.environ.get("DS_EP_RUN") != "1", reason="Use scripts/run_deepseek_v41_ep.sh")


def _setup(monkeypatch: pytest.MonkeyPatch, *, rollout: bool) -> tuple:
    root = Path(os.environ["DS_EP_CROP"]).resolve()
    data = Path(os.environ["RL_ST_DATA"]).resolve()
    ep = int(os.environ.get("DS_EP", "4"))
    profile = "3l16e" if os.getenv("DS_EP_PARITY") == "1" else None
    actor = preflight(root, data, ep, rollout=rollout, profile=profile)
    devices = [int(value) for value in os.environ["RL_ST_DEVICES"].split(",")]
    require(len(devices) == len(set(devices)) == CASE.world and min(devices) >= 0, "Allocate eight distinct NPUs")
    monkeypatch.setenv("RL_ST_BACKEND", "host")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", ",".join(map(str, devices)))
    monkeypatch.setenv("HCCL_IF_BASE_PORT", "62000")
    monkeypatch.setenv("HCCL_NPU_SOCKET_PORT_RANGE", "62000-62099")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    phase = "rl" if rollout else ("parity" if os.getenv("DS_EP_PARITY") == "1" else "compare")
    if phase == "parity" and os.getenv("DS_PARITY_CASE", "a") != "a":
        phase += "-" + os.environ["DS_PARITY_CASE"]
    if rollout and os.environ.get("DS_VLLM_EP") == "1":
        require(actor["n_routed_experts"] % CASE.world == 0, "Native DP8 EP requires a multiple of 8 experts")
        phase = "rl-vllm-ep"
    target = Path(os.environ.get("RL_ST_RESULT_ROOT", REPO_ROOT / "output")).resolve()
    output = target / f"v41-{phase}-ep{ep}-{uuid4().hex[:10]}"
    output.mkdir(parents=True)
    print(f"DS_EP_RESULT {output}", flush=True)
    return root, data, ep, actor, output


def _launch(root: Path, data: Path, output: Path, ep: int, *, rollout: bool, parity=False, case="a") -> None:
    output.mkdir(parents=True, exist_ok=True)
    config = recipe(root, data, output, ep, available_port(), rollout=rollout,
                    vllm_ep=os.environ.get("DS_VLLM_EP") == "1")
    path = output / "recipe.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    args = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr=127.0.0.1",
            f"--nproc-per-node={CASE.world}", "--module", "tests.st._deepseek_v41_ep_worker", str(path)]
    if rollout:
        args.append("--rollout")
    if parity:
        args.extend(["--parity", "--parity-case", case])
    print(f"EP{ep} log {output / 'phase-1.log'}", flush=True)
    execute(args, output, 1, output.name, int(os.environ["RL_ST_TIMEOUT"]), "")


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level2", card_mark="allcards", essential_mark="essential")
def test_deepseek_v41_ep_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare the same per-rank raw GSM8K prompt with and without trainer EP."""
    root, data, ep, actor, output = _setup(monkeypatch, rollout=False)
    reports = []
    for degree in (1, ep):
        folder = output / f"ep{degree}"
        _launch(root, data, folder, degree, rollout=False)
        reports.append(validate_ranks(folder, degree, actor, rollout=False))
    compare(*reports, output, float(os.environ.get("DS_EP_ATOL", "0.05")))
    print((output / "comparison.json").read_text(encoding="utf-8"))


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level2", card_mark="allcards", essential_mark="essential")
def test_deepseek_v41_ep_grpo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise actor backward, native vLLM rollout, and two full-gather publications."""
    root, data, ep, actor, output = _setup(monkeypatch, rollout=True)
    _launch(root, data, output, ep, rollout=True)
    validate_ranks(output, ep, actor, rollout=True)
    validate_training(output, require_grad=os.environ.get("DS_EP_REQUIRE_GRAD") == "1")


@pytest.mark.skipif(os.getenv("DS_EP_PARITY") != "1", reason="Explicit gradient storage opt-in required")
@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level2", card_mark="allcards", essential_mark="essential")
def test_deepseek_v41_ep_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run independent reference/candidate workers with identical prompts and no updates."""
    selected = os.getenv("DS_PARITY_CASE", "a")
    require(selected in (*PARITY_PAIRS, "b", "all", "extra"), "Invalid TC04 variant")
    cases = {"all": ("a", "b1", "b8", "c", "d", "e"), "extra": ("f", "g", "h", "i"),
             "b": ("b1", "b8")}.get(selected, (selected,))
    root, data, _, actor, output = _setup(monkeypatch, rollout=False)
    summary = {}
    for case in cases:
        directory = output / case if len(cases) > 1 else output
        for name, degree in parity_pair(case):
            _launch(root, data, directory / name, degree, rollout=False, parity=True, case=case)
        result = check_parity(directory, actor, case, enforce=False)
        fields = ("passed", "diagnostic", "max_nll_delta", "max_logit_relative_l2")
        summary[case] = {key: result[key] for key in fields}
        summary[case].update(max_logprob=result["forward"]["max_abs"], over_atol=result["forward"]["over_atol"],
                             failed_gradients=len(result["failed_gradients"]))
        if case == "i":
            summary[case]["transport_passed"] = result["transport_passed"]
        save_json(output / "summary.json", summary)
        print(f"DS_PARITY {case} {summary[case]} {directory / 'parity.json'}", flush=True)
    failed = [case for case in cases if not summary[case]["passed"]]
    require(not failed, f"TC04 parity failed for {failed}. See {output / 'summary.json'}")
