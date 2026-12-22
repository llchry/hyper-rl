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
"""CPU coverage of V4.1 diagnostic controls and the multi-case launcher."""
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from tests.st import _v41_diagnostics as diag
from tests.st import deepseek_v41_ep as ep
from tests.st import test_deepseek_v41_ep as runner
from tests.ut.utils.deepseek_v41_rl_checks import _record


class _Gate(torch.nn.Module):
    scoring_func = "sigmoid"
    routed_scaling_factor = 1.5

    def forward(self, x):
        values, ids = x.sigmoid().topk(6)
        return x, values, ids


class _Experts(torch.nn.Module):
    def forward(self, states, ids, weights):
        return (states[:, None, :] * (ids + 1).unsqueeze(-1) * weights.unsqueeze(-1)).sum(1)


def _model():
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList()
    for _ in range(3):
        block = torch.nn.Module()
        block.mlp = torch.nn.Module()
        block.mlp.shared_experts = torch.nn.Identity()
        block.mlp.experts = _Experts()
        block.mlp.gate = _Gate()
        model.layers.append(block)
    return model


def test_replay(tmp_path):
    """Preserve rank-specific ID order, differentiable weights, replay and cleanup."""
    model = _model()
    x = torch.arange(16.).reshape(1, 16).requires_grad_()
    ids = [[5, 1, 2, 0, 4, 3]]
    for layer in range(3):
        ep.save_json(tmp_path / f"moe-2-layers.{layer}.mlp-replay.json", ids)
    report = dict(rank=2, parity_case="c", ep=8, diagnostic_calls=0)
    gate = model.layers[0].mlp.gate

    def block(value):
        _, weights, actual = gate(value)
        assert actual.tolist() == ids
        torch.testing.assert_close(weights.sum(), torch.tensor(1.5))
        return weights.square().sum()

    with ExitStack() as stack:
        diag.install_diagnostic(stack, model, report, tmp_path, 1, x.device)
        checkpoint(block, x, use_reentrant=False).backward()
    assert report["diagnostic_calls"] >= 1
    assert x.grad[:, :6].abs().sum() > 0 and x.grad[:, 6:].abs().sum() == 0
    assert gate(x)[2].tolist() != ids
    ep.save_json(tmp_path / "moe-2-layers.0.mlp-replay.json", [[0] * 6])
    with pytest.raises(AssertionError, match="Invalid replay IDs"), ExitStack() as stack:
        diag.install_diagnostic(stack, model, report, tmp_path, 1, x.device)


def test_unfused(tmp_path):
    """Pass the pinned HP flag explicitly, then restore even after an error."""
    calls = []

    def routed(module, hidden, **kwargs):
        calls.append(kwargs)
        return hidden

    adapter = SimpleNamespace(ep_routed_forward=routed)
    report = dict(parity_case="d", ep=8, diagnostic_calls=0)
    with pytest.MonkeyPatch.context() as patcher, ExitStack() as stack:
        patcher.setattr(diag, "import_module", lambda name: adapter)
        diag.install_diagnostic(stack, _model(), report, tmp_path, 1, torch.device("cpu"))
        adapter.ep_routed_forward(None, 1, router_fn=None, ep_group=None)
    assert adapter.ep_routed_forward is routed and report["diagnostic_calls"] == 1
    assert calls[0]["use_fused_moe_token_permute_and_unpermute"] is False


def test_fp32_control(tmp_path, monkeypatch):
    """Use actual HP dispatch sorting, with local stand-ins only for cross-rank operations."""
    model = _model()
    block = model.layers[0].mlp
    block.experts.local_expert_count = 2
    states = torch.tensor([[1., 3.], [4., 7.]], requires_grad=True)
    weights = torch.tensor([[.125, .75, .625], [.5, .75, .25]], requires_grad=True)
    ids = torch.tensor([[7, 0, 9], [15, 2, 3]])
    reference = block.experts(states, ids, weights)
    report = dict(parity_case="e", ep=1, diagnostic_calls=0)
    with ExitStack() as stack:
        diag.install_diagnostic(stack, model, report, tmp_path, 2, states.device)
        left = block.experts(states, ids, weights)
    torch.testing.assert_close(left, reference)
    assert report["diagnostic_calls"] == 1
    monkeypatch.setattr(diag.hp_experts, "ep_exchange_counts", lambda counts, group: counts)
    monkeypatch.setattr(diag.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(diag.hp_experts, "_run_ep_local_experts",
                        lambda module, x, indices, *args: x * (indices + 1))
    right = diag._distributed_fp32(block, states.unsqueeze(0), lambda mod, x: (ids, weights),
                                  SimpleNamespace(size=lambda: 8)).squeeze(0)
    torch.testing.assert_close(left, right)
    for output in (left, right):
        grads = torch.autograd.grad(output.sum(), (states, weights))
        expected = torch.autograd.grad(reference.sum(), (states, weights), retain_graph=True)
        torch.testing.assert_close(grads, expected)
    slots = torch.tensor([[[256.], [1.], [-256.]]], dtype=torch.bfloat16)
    assert diag._combine(slots, ids[:1].sort().values, torch.ones(1, 3)).item() == 1


def test_real_expert_fp32_gradients(monkeypatch):
    """Compare HF and HP local expert math with an identity one-rank transport."""
    from copy import deepcopy
    from transformers import DeepseekV4Config
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Experts

    config = DeepseekV4Config()
    config.num_local_experts = 16
    config.hidden_size = 16
    config.intermediate_size = 12
    config.swiglu_limit = 10.
    config._experts_implementation = "eager"
    rng = torch.Generator().manual_seed(42)
    experts = DeepseekV4Experts(config)
    for param in experts.parameters():
        torch.nn.init.normal_(param, std=.1, generator=rng)
    states = torch.randn(12, 16, requires_grad=True, generator=rng)
    weights = torch.rand(12, 6, requires_grad=True, generator=rng)
    ids = torch.rand(12, 16, generator=rng).topk(6).indices
    left = diag._local_fp32(experts, dict(diagnostic_calls=0))(states, ids, weights)
    torch.testing.assert_close(left, experts(states, ids, weights))
    block = SimpleNamespace(experts=deepcopy(experts))
    hp = diag.hp_experts
    hp.bind_local_expert_forward(block, 1, apply_gate=block.experts._apply_gate)
    monkeypatch.setattr(hp, "ep_exchange_counts", lambda v, group: v)
    monkeypatch.setattr(hp, "ep_all_to_all", lambda v, *args: v)
    monkeypatch.setattr(diag.dist, "get_rank", lambda group: 0)
    right = diag._distributed_fp32(block, states.unsqueeze(0), lambda *args: (ids, weights),
                                   SimpleNamespace(size=lambda: 1)).squeeze(0)
    torch.testing.assert_close(left, right)
    expected = torch.autograd.grad(left.sum(), (states, weights, *experts.parameters()))
    actual = torch.autograd.grad(right.sum(), (states, weights, *block.experts.parameters()))
    torch.testing.assert_close(expected, actual)


@pytest.mark.parametrize("case", list(ep.PARITY_PAIRS))
def test_pair_reports(tmp_path, case):
    """Validate repeat comparisons, communication evidence and fixed-route checks."""
    actor = {"num_hidden_layers": 3, "n_routed_experts": 16, "num_experts_per_tok": 6}
    for name, degree in ep.parity_pair(case):
        folder = tmp_path / name
        folder.mkdir()
        ep.save_json(folder / "gradients.json", {"mlp.experts.down_proj": dict(norm=1, max_abs=0, relative_l2=0)})
        for rank in range(8):
            row = _record(1, rank)
            row.update(ep=degree, ep_rank=rank % degree, group=list(range(8)) if degree == 8 else [rank],
                       input_sha256=str(rank), tokens=2, log_probs=[-1.0], logit_shape=[1, 2, 10],
                       logits={"relative_l2": 0.0}, nll=1., parity_case=case, forward_diagnostic_calls=3,
                       moe={str(i): {"changed_tokens": 0} for i in range(3)})
            row["layers"]["third"] = dict(row["layers"]["mlp"])
            for stats in row["layers"].values():
                stats.update(rows=12, experts=2, local_weights={"gate_up_proj": [2, 4, 2], "down_proj": [2, 2, 2]})
            ep.save_json(folder / f"rank{rank}.json", row)
    result = ep.check_parity(tmp_path, actor, case)
    assert result["passed"] and result["degrees"] == list(ep.PARITY_PAIRS[case])
    if case == "c":
        row["moe"]["0"]["changed_tokens"] = 1
        ep.save_json(folder / "rank7.json", row)
        with pytest.raises(AssertionError, match="did not replay"):
            ep.check_parity(tmp_path, actor, case)


def test_suite_continues_after_drift(tmp_path, monkeypatch):
    """A failing formal comparison cannot be masked by passing diagnostic runs."""
    launches = []
    monkeypatch.setenv("DS_PARITY_CASE", "all")
    monkeypatch.setattr(runner, "_setup", lambda *a, **kw: (None, None, 8, {}, tmp_path))
    monkeypatch.setattr(runner, "_launch", lambda root, data, folder, degree, **kw: launches.append((folder, degree)))
    monkeypatch.setattr(runner, "check_parity", lambda path, actor, case, enforce: dict(
        passed=case != "a", diagnostic=case != "a", max_nll_delta=0, max_logit_relative_l2=0,
        forward=dict(max_abs=0, over_atol=0), failed_gradients=[]))
    with pytest.raises(AssertionError, match="parity failed"):
        runner.test_deepseek_v41_ep_parity(monkeypatch)
    assert len(launches) == len({path for path, _ in launches}) == 12
    assert [degree for _, degree in launches] == [1, 8, 1, 1, 8, 8, 1, 8, 1, 8, 1, 8]
    assert len(ep.read_json(tmp_path / "summary.json")) == 6
