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
"""Exercise loader, Adam and FP32 diagnostics without launching distributed workers."""
from types import SimpleNamespace

import pytest

from tests.st._resume_diagnostics import adam_progress, adam_snapshot, fp32_layout, rng_event, trace_loader
from tests.st.resume_checks import Checks


def test_iterator_attribution():
    """A nested epoch rollover must attribute a draw to iter, not to the surrounding next."""
    draws = []

    class Loader:
        def __iter__(self):
            draws.append(1)
            return iter([1])

    loader = Loader()
    events = []

    def mark(name):
        rng_event(events, name, 3, lambda: str(len(draws)))

    with trace_loader(loader, mark):
        mark("next.before")
        assert next(iter(loader)) == 1
        mark("next.after")
        iter(Loader())
    iter(loader)
    assert [item["event"] for item in events if item["changed"]] == ["iter.after"], events
    assert len(events) == 4 and len(draws) == 3, events


class _Tensor:
    """Tiny local fake with independent tensor identity and storage identity."""

    device = "cpu"
    shape = (1,)

    def __init__(self, value=1, dtype="torch.float32", address=1):
        self.value, self.dtype, self.address = value, dtype, address

    def detach(self):
        return self

    def isfinite(self):
        return _Tensor(self.value != float("inf"))

    def all(self):
        return self

    def any(self):
        return self

    def item(self):
        return self.value

    def ne(self, other):
        return _Tensor(self.value != other)

    def numel(self):
        return 1

    def untyped_storage(self):
        return self

    def data_ptr(self):
        return self.address


@pytest.mark.parametrize("location,end,moment,expected", [
    ("group", 3, 1, "advanced"), ("parameter", 3, 1, "advanced"),
    ("group", 2, 1, "counter_mismatch"), ("parameter", 4, 1, "counter_mismatch"),
    ("missing", 3, 1, "unknown"), ("group", 3, 0, "zero_moment"),
    ("parameter", 3, float("inf"), "nonfinite"),
])
def test_adam_progress(location, end, moment, expected):
    """A resumed step must advance once with initialized finite moment evidence."""
    p = _Tensor()
    state = dict(exp_avg=_Tensor(moment), exp_avg_sq=_Tensor())
    group = dict(params=[p])
    leaf = SimpleNamespace(param_groups=[group], state={p: state})
    opt = SimpleNamespace(chained_optimizers=[leaf])
    counter = {"group": group, "parameter": state}.get(location, {})
    counter["step"] = 2
    before = adam_snapshot(opt, False)
    counter["step"] = end
    after = adam_snapshot(opt, True)
    assert adam_progress(before, after, fresh=False) == expected, after


def test_adam_lazy_init():
    """Uninitialized fresh state is allowed only before the first update."""
    p = _Tensor()
    group = dict(params=[p])
    leaf = SimpleNamespace(param_groups=[group], state={})
    opt = SimpleNamespace(chained_optimizers=[leaf])
    before = adam_snapshot(opt, False)
    assert not leaf.state, leaf.state
    group["step"] = 1
    leaf.state[p] = dict(exp_avg=_Tensor(), exp_avg_sq=_Tensor())
    after = adam_snapshot(opt, True)
    assert adam_progress(before, after, fresh=True) == "advanced", after
    assert adam_progress(before, after, fresh=False) == "unknown", before


@pytest.mark.parametrize("mode,expected", [
    ("native", "PASS"), ("independent", "PASS"), ("omitted", "FAIL"),
    ("changed", "FAIL"), ("alias", "INCONCLUSIVE"),
])
def test_fp32_ownership(mode, expected):
    """Distinguish direct FP32, aliasing, loss of a real master and changed exported bytes."""
    native = mode == "native"
    model = _Tensor(dtype="torch.float32" if native else "torch.bfloat16")
    model.requires_grad = True
    main = model if native else _Tensor(address=1 if mode == "alias" else 2)
    leaf = SimpleNamespace(param_groups=[dict(params=[main])])
    opt = SimpleNamespace(chained_optimizers=[leaf], _main_param_by_fqn={} if native else {"p": main})
    actor = SimpleNamespace(actor_model=SimpleNamespace(named_parameters=lambda: [("p", model)]), optimizer=opt)
    saved = {} if native or mode == "omitted" else {"p": _Tensor(2 if mode == "changed" else 1)}
    layout = fp32_layout(actor, {"_mixed_precision_optimizer": {"fp32_from_fp16_params": saved}},
                         lambda x: x.value)
    assert layout["native_only"] == native, layout
    checks = Checks()
    checks.equal("control", 1, 1)
    trace = ["begin.after", "iter.before", "iter.after", "next.before", "next.after", "generate.before"]
    checks.diagnostics("C", dict(job="C", cpu_trace=[dict(event=name, step=0, sha256="cpu") for name in trace],
                                 steps=[dict(lr=[1])], adam=[dict(status="advanced")], fp32=layout))
    assert checks.status == expected, (layout, checks.errors, checks.missing)


@pytest.mark.parametrize("fault", ["none", "skip_cpu", "skip_device", "advance_cpu"])
def test_controlled_generators(fault):
    """Use two independent CPU generators to exercise restore faults without an accelerator."""
    import torch

    def snapshot(streams):
        state = {key: gen.get_state().tolist() for key, gen in streams.items()}
        outputs = {}
        for key, gen in streams.items():
            clone = torch.Generator()
            clone.set_state(gen.get_state())
            outputs[key] = torch.rand(8, generator=clone).tolist()
        return dict(state, next_rng=outputs)

    streams = {key: torch.Generator().manual_seed(seed) for seed, key in enumerate(("cpu_rng", "device_rng"))}
    before = snapshot(streams)
    for gen in streams.values():
        torch.rand(8, generator=gen)
    saved = snapshot(streams)
    restart = {key: torch.Generator().manual_seed(42) for key in streams}
    pre_load = snapshot(restart)
    skipped = {"skip_cpu": "cpu_rng", "skip_device": "device_rng"}.get(fault)
    for key, gen in restart.items():
        if key != skipped:
            gen.set_state(streams[key].get_state())
    if fault == "advance_cpu":
        torch.rand(1, generator=restart["cpu_rng"])
    checks = Checks()
    checks.controlled_rng("N", dict(S0=saved, rng_control=dict(before=before, advanced=saved)),
                          dict(S2=snapshot(restart), rng_control=dict(pre_load=pre_load)))
    assert checks.status == ("PASS" if fault == "none" else "FAIL"), checks.errors
