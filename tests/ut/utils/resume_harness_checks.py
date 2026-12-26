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
"""Explicit phase-0 tests for the optional ST checkout. No Torch required."""

from copy import deepcopy
import json
import random

import pytest
import yaml

from examples.gsm8k.scripts.deepseek_v41_runtime import _configure_training, _prepare_models
from tests.st import _launch, checkpoint_resume as suite
from tests.st.checkpoint_resume import prepare_job
from tests.st.resume_checks import Checks, expected_batch, reload_comparison


@pytest.mark.parametrize("change,error", [
    ({}, None), ({"logprobs": [-0.15321]}, "atol"), ({"tokens": [[9]]}, "tokens"),
    ({"version": 0}, "version"), ({"mask": [False]}, "mask"),
    ({"logprobs": [float("nan")]}, "invalid_logprobs"), ({"logprobs": []}, "invalid_logprobs"),
])
def test_reload_comparison(change, error):
    """The diagnostic must flag each independent failure even for matching greedy tokens."""
    left = dict(version=0, tokens=[[7]], mask=[True], logprobs=[-0.1])
    right = {**left, "version": 1, **change}
    result = reload_comparison(left, right, (0, 1), 0.01)
    assert result["errors"] == ([error] if error else [])
    assert result["over_atol"] == ([0] if error == "atol" else [])


def _job(name, rank):
    """Use distinguishable local states and a globally aligned mock training history."""
    state = dict(model={"weight": rank}, optimizer=dict(exp_avg=1, exp_avg_sq=2, step=2,
                                                       fp32_from_fp16_params=[0.9984]),
                 scheduler={"epoch": 2}, dataloader={"yielded": 2}, cpu_rng=[0, 1], device_rng=[2, 3],
                 progress={"global_step": 2}, next_rng=dict(cpu_rng=[4], device_rng=[5]))
    record = dict(job=name, rank=rank, dp=rank, max_steps=4, closed=True, hardware="fixture",
                  versions={"test": "1"}, updated=True, rng_used=True, lr_changed=True, probe_neutral=True,
                  adam_advanced=True, steps=[], saves=[],
                  fp32=dict(independent=1, exported=1, native_only=False, invalid=[], unresolved=[], extra=[],
                            bindings={"weight": {"matches": True}}))
    publish = ["publish.before", "publish.after"] if name in ("B", "D") else []
    events = ["begin.after", *publish, "iter.before", "iter.after", "next.before", "next.after", "generate.before"]
    events.extend(["generate.before"] * ({"A": 3}.get(name, 1)))
    start = 2 if publish else 0
    record["cpu_trace"] = [dict(event=event, changed=False, step=start, sha256="cpu") for event in events]
    if name != "C":
        record["cpu_trace"][-1:-1] = [dict(event=event, changed=False, step=3, sha256="cpu")
                                      for event in ("iter.before", "iter.after")]
    initial = dict(cpu_rng=[9], device_rng=[8], next_rng=dict(cpu_rng=[7], device_rng=[6]))
    if name == "C":
        record["rng_control"] = dict(before=initial, advanced=deepcopy(
            {key: state[key] for key in ("cpu_rng", "device_rng", "next_rng")}))
    elif name == "D":
        record["rng_control"] = dict(pre_load=initial)
    else:
        record["rng_used"] = False
    if name in ("B", "D"):
        record.update(S1=deepcopy(state), S2=deepcopy(state), publication=[2, True])
    else:
        record["S0"] = state
    for i in range(3 if name in ("B", "D") else 1, 3 if name == "C" else 5):
        epoch, samples = expected_batch(i, rank)
        record["steps"].append(dict(step=i, epoch=epoch, samples=samples, prompt_ids=samples.copy(),
                                    prompt={"tokens": [i], "mask": [1]}, tokens=[i], mask=[1], attention=[1],
                                    owner=True, trajectory_ids=["entry"], rng=[i], next_rng=[i + 1],
                                    lr=[[i]], after_lr=[i + 1],
                                    responses=1, valid_tokens=1, requested=i - 1, admitted=i - 1,
                                    served=[i - 1], published=i))
        if i % 2 == 0:
            record["saves"].append(i)
    record["adam"] = [dict(status="advanced") for _ in record["steps"]]
    return record


def _check(mutate=None, pair="F"):
    source, resumed = "AB" if pair == "F" else "CD"
    left = {i: _job(source, i) for i in range(8)}
    right = {i: _job(resumed, i) for i in range(8)}
    if mutate:
        mutate(right)
    checks = Checks()
    checks.job(source, left)
    checks.job(resumed, right)
    checks.pair(pair, left, right)
    return checks


@pytest.mark.parametrize("path", [
    ("S2", "model", "weight"), ("S2", "optimizer", "exp_avg"), ("S2", "optimizer", "exp_avg_sq"),
    ("S2", "optimizer", "step"), ("S2", "optimizer", "fp32_from_fp16_params", 0),
    ("S2", "device_rng", 0), ("steps", 0, "samples", 0), ("steps", 0, "prompt", "tokens", 0),
    ("steps", 0, "prompt", "mask", 0), ("steps", 0, "served", 0), ("steps", 0, "lr", 0, 0),
], ids=[f"SELF-{i:03d}" for i in range(1, 12)])
def test_single_change(path):
    """One altered value must produce a localized failure."""
    def mutate(records):
        node = records[3]
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] += 1

    checks = _check(mutate)
    assert checks.status == "FAIL" and any("rank_3" in error for error in checks.errors), checks.errors


@pytest.mark.parametrize("key", ["cpu_rng", "device_rng"])
@pytest.mark.parametrize("fault", ["skip", "extra_draw", "same_start", "missing"])
def test_rng_control(key, fault):
    """A skipped restore or extra draw must fail even if the other stream is correct."""
    def mutate(records):
        record = records[2]
        pre = record["rng_control"]["pre_load"]
        if fault == "skip":
            record["S2"][key] = pre[key]
            record["S2"]["next_rng"][key] = pre["next_rng"][key]
        elif fault == "extra_draw":
            record["S2"]["next_rng"][key] = [99]
        elif fault == "same_start":
            pre[key] = record["S1"][key]
        else:
            del record["rng_control"]

    checks = _check(mutate, pair="N")
    expected = "FAIL" if fault in ("skip", "extra_draw") else "INCONCLUSIVE"
    assert checks.status == expected, (checks.errors, checks.missing)
    assert any(f"VALID-004.{key}" in s for s in checks.errors + checks.missing), checks.status


@pytest.mark.parametrize("key", ["cpu_rng", "device_rng"])
def test_no_rng_stimulus(key):
    """The source must have independently advanced both live generators."""
    source = _job("C", 0)
    source["rng_control"]["before"][key] = source["S0"][key]
    checks = Checks()
    checks.controlled_rng("N", source, _job("D", 0))
    assert checks.status == "FAIL", checks.errors


@pytest.mark.parametrize("fault", ["dtype", "count", "export", "model"])
def test_native_layout_corruption(fault):
    """Native FP32 requires direct ownership, no masters and strict model equality."""
    jobs = {name: {i: _job(name, i) for i in range(8)} for name in "AB"}
    for records in jobs.values():
        for record in records.values():
            record["fp32"] = _native()
            for key in ("S0", "S1", "S2"):
                if key in record:
                    record[key]["optimizer"]["fp32_from_fp16_params"] = {}
    if fault == "dtype":
        jobs["B"][0]["fp32"]["model_dtypes"] = {"torch.bfloat16": 1}
    elif fault == "count":
        jobs["B"][0]["fp32"]["direct"] = 0
    elif fault == "export":
        jobs["A"][0]["S0"]["optimizer"]["fp32_from_fp16_params"] = {"p": 1}
    else:
        jobs["B"][0]["S2"]["model"]["weight"] += 1
    checks = Checks()
    for name, records in jobs.items():
        checks.job(name, records)
    checks.pair("F", jobs["A"], jobs["B"])
    assert checks.status == "FAIL", (checks.errors, checks.missing)


def _native():
    return dict(native_only=True, direct=1, independent=0, exported=0, bindings={},
                invalid=[], unresolved=[], extra=[], model_dtypes={"torch.float32": 1},
                optimizer_dtypes={"torch.float32": 1})


def test_normal_restart_iterator_drift():
    """D has no continuous twin but must still reject an extra CPU draw in iter()."""
    def mutate(records):
        events = records[3]["cpu_trace"]
        next(item for item in events if item["event"] == "iter.after")["sha256"] = "advanced"

    checks = _check(mutate, pair="N")
    assert checks.status == "FAIL" and any("D.rank_3.RNG.iterator" in e for e in checks.errors), checks.errors


def test_missing_rank():
    """SELF-012: no record is inconclusive, even when every other rank agrees."""
    checks = _check(lambda records: records.pop(7))
    assert checks.status == "INCONCLUSIVE" and checks.missing, checks.errors


def test_swapped_state():
    """SELF-013: rank identifiers alone cannot certify the restored shards."""
    def swap(records):
        for key in ("S1", "S2"):
            records[0][key], records[1][key] = records[1][key], records[0][key]

    checks = _check(swap)
    assert checks.status == "FAIL" and any("S0-S1" in error for error in checks.errors), checks.errors


@pytest.mark.parametrize("pair", ["F", "N"])
def test_matching(pair):
    """SELF-014: complete matching histories must pass both independent contracts."""
    checks = _check(pair=pair)
    assert checks.status == "PASS", (checks.errors, checks.missing)


def test_independent_restart():
    """N has no same-source generation RNG reference, but still checks DP samples."""
    def mutate(records):
        records[4]["steps"][0]["samples"].reverse()

    assert _check(mutate, pair="N").status == "FAIL", "Wrong next samples escaped the independent oracle"


def test_sampler_epoch():
    """Verify the whole shuffled epoch, dropped tail and absence of global RNG consumption."""
    before = random.getstate()
    batches = [expected_batch(step, rank, size=51) for step in range(1, 4) for rank in range(8)]
    indices = list(range(51))
    random.Random(42).shuffle(indices)
    assert sorted(x for _, batch in batches for x in batch) == sorted(indices[:48]), "Wrong DP tail"
    assert expected_batch(4, 0)[0] == 1 and expected_batch(3, 0)[0] == 0, "Wrong epoch boundary"
    assert random.getstate() == before, "Sampler check advanced the training RNG"


def test_horizon(tmp_path):
    """No phase may shorten scheduler construction or overwrite another job."""
    for job in "ABCD":
        config = prepare_job(job, 18000, tmp_path, tmp_path, tmp_path)
        train = config["train"]
        assert train["max_steps"] == 4 and train["optimizer"]["fp32_main_params"], job
        assert train["optimizer"]["lr_warmup_ratio"] > 0 and not config["evaluation"]["enabled"], job
        source = {"B": "A", "D": "C"}.get(job)
        expected = str(tmp_path / source / "checkpoints/step_2") if source else None
        assert train["checkpoint"]["load_path"] == expected, job
        assert train["checkpoint"]["output_dir"] == str(tmp_path / job / "checkpoints"), job


def _exports(root, monkeypatch, mode="full"):
    """Provide file identities for preflight without loading weights."""
    hf, rollout = root / "hf", root / "vllm"
    text = dict(model_type="deepseek_v4", architectures=["DeepseekV41ForCausalLM"],
                v41_model_mode=mode, num_hidden_layers=4, n_routed_experts=4, num_experts_per_tok=2)
    for path, config in ((hf, text), (rollout, {"text_config": text})):
        path.mkdir()
        (path / "config.json").write_text(json.dumps(config))
        (path / "tokenizer.json").touch()
        (path / "model.safetensors").touch()
    for split in ("train", "test"):
        (root / f"{split}.parquet").touch()
    monkeypatch.setenv("VLLM_MODEL", str(rollout))
    monkeypatch.setenv("RL_ST_MODEL", str(hf))
    monkeypatch.setenv("RL_ST_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("RL_ST_DATA", str(root))
    monkeypatch.setenv("RL_ST_BACKEND", "host")
    monkeypatch.setenv("RL_ST_V41_MODE", "full")
    monkeypatch.delenv("RL_ST_RESUME_MODEL", raising=False)
    return hf, rollout


@pytest.mark.parametrize("flash", [True, False])
@pytest.mark.parametrize("gap", [False, True])
def test_four_job_reporting(tmp_path, monkeypatch, gap, flash):
    """Exercise serial execution and report aggregation with synthetic worker records."""
    if flash:
        hf, rollout = _exports(tmp_path, monkeypatch)
    else:
        monkeypatch.setenv("RL_ST_RESUME_MODEL", "qwen3")
        monkeypatch.setattr(suite.runtime, "resources", lambda _: (tmp_path, tmp_path, "", list(range(8))))
    order = []
    monkeypatch.setattr(suite.runtime, "host_runner", lambda: True)
    monkeypatch.setattr(suite.runtime, "command", lambda *args, **kwargs: kwargs["resume_job"])

    def execute(job, output, phase, *_):
        order.append(job)
        path = output / job
        config = yaml.safe_load((output / f"phase-{phase}.yaml").read_text(encoding="utf-8"))
        if flash:
            assert config["model"]["weights_path"] == str(hf.resolve()), job
            assert config["rollout"]["vllm"]["model_path"] == str(rollout.resolve()), job
            assert config["model"]["registry_name"] == "deepseek_v41", job
            assert config["train"]["micro_batch_size"] == 1, job
            assert config["train"]["response_mini_batch_size"] == 8, job
            assert config["rollout"]["collect_log_probs"], job
            assert config["data"]["prompt_column"] == "question", job
            (output / f"phase-{phase}.prepared.yaml").write_text(yaml.safe_dump(config))
        if job in "AC":
            directory = path / "checkpoints/step_2"
            directory.mkdir(parents=True)
            (directory / "resolved_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        for rank in range(8):
            if gap and job == "D" and rank == 3:
                continue
            record = _job(job, rank)
            if flash:
                record["fp32"] = _native()
                for key in ("S0", "S1", "S2"):
                    if key in record:
                        record[key]["optimizer"]["fp32_from_fp16_params"] = {}
            (path / f"rank_{rank}.json").write_text(json.dumps(record), encoding="utf-8")

    monkeypatch.setattr(suite.runtime, "execute", execute)
    report = {"jobs": {}, "status": "RUNNING"}
    checks = Checks()
    suite._run(tmp_path, report, checks)
    suite._report(tmp_path, report, checks)
    assert order == list("ABCD"), order
    expected = "INCONCLUSIVE" if gap else "PASS"
    assert json.loads((tmp_path / "result.json").read_text())["status"] == expected, report
    assert expected in (tmp_path / "report.md").read_text(encoding="utf-8"), report
    assert report["coverage"]["independent_fp32"] == ("NOT_COVERED" if flash else "OBSERVED"), report
    assert report["coverage"]["controlled_rng_records"] == 16 - int(gap), report


@pytest.mark.parametrize("field", ["updated", "adam_advanced"])
def test_inactive_baseline(field):
    """No update across all local shards cannot establish recovery."""
    def deactivate(records):
        for record in records.values():
            record[field] = False

    assert _check(deactivate).status == "INCONCLUSIVE", field


@pytest.mark.parametrize("nested", [False, True])
def test_legacy_4l8e_view(tmp_path, monkeypatch, nested):
    """A confirmed shared export gets a private training config and unchanged inference files."""
    hf, vm = _exports(tmp_path, monkeypatch)
    config = json.loads((hf / "config.json").read_text())
    del config["v41_model_mode"]
    config.update(n_routed_experts=8, num_experts_per_tok=6)
    if nested:
        config["text_config"] = dict(config)
    original = json.dumps(config)
    (vm / "config.json").write_text(original)
    with pytest.raises(ValueError, match="Found .*hf"):
        suite.resolve_4l8e_hf(vm, vm, tmp_path)
    view = suite.resolve_4l8e_hf(vm, vm, tmp_path, allow_legacy=True)
    assert suite.checkpoint_text(view)["v41_model_mode"] == "validation_crop", view
    assert (vm / "config.json").read_text() == original, vm
    assert (view / "model.safetensors").samefile(vm / "model.safetensors"), view
    monkeypatch.setenv("RL_ST_V41_MODE", "validation_crop")
    monkeypatch.setenv("RL_ST_ORIGINAL_4L8E_HF", str(vm))
    report = {}
    suite._flash_assets(view, report)
    assert report["v41"]["declared"] is False, report


def test_4l8e_protects_mode_and_layout(tmp_path, monkeypatch):
    """Even explicit legacy mode must not relabel full or incompatible exports."""
    hf, vm = _exports(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="Expected 4L8E"):
        suite.resolve_4l8e_hf(hf, vm, tmp_path, allow_legacy=True)
    for path in (hf, vm):
        config = json.loads((path / "config.json").read_text())
        config.get("text_config", config)["n_routed_experts"] = 8
        (path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Conflicting"):
        suite.resolve_4l8e_hf(hf, vm, tmp_path, allow_legacy=True)
    with pytest.raises(ValueError, match="Keep results outside"):
        suite.resolve_4l8e_hf(hf, vm, hf, allow_legacy=True)


@pytest.mark.parametrize("layers,heads,accepted", [
    ([], None, True), ([], 4, False), ([1], None, False), ([1], 4, False), ([1], 8, True),
])
def test_engram_runtime_contract(tmp_path, monkeypatch, layers, heads, accepted):
    """Empty Flash tables may omit head metadata. Present but inconsistent values must fail."""
    hf, vm = _exports(tmp_path, monkeypatch, "validation_crop")
    for key in ("ENGRAM_ASSETS", "EP", "EDP_SHARD", "ASCEND_RT_VISIBLE_DEVICES", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)
    for path in (hf, vm):
        config = json.loads((path / "config.json").read_text())
        text = config.get("text_config", config)
        text.update(n_routed_experts=8, num_experts_per_tok=6)
        if path == hf:
            text["v41_engram_layer_ids"] = layers
        else:
            text.update(engram_layer_ids=layers, engram_n_heads=8)
        (path / "config.json").write_text(json.dumps(config))
    metadata = {"layer_ids": layers}
    if heads is not None:
        metadata["num_heads"] = heads
    (hf / "engram_assets.json").write_text(json.dumps(metadata))
    config = prepare_job("A", 18501, hf, tmp_path, tmp_path, vm)
    _configure_training(config, hf, suite.checkpoint_text(hf))
    rules = config["train"]["plan_overrides"]
    assert any(rule["match"] == "model.layers.*.engram" for rule in rules) == bool(layers), rules
    work = tmp_path / "runtime"
    work.mkdir()
    if accepted:
        _prepare_models(work, hf, vm, crop=True)
        assert suite.checkpoint_text(work / "rollout")["engram_layer_ids"] == layers
    else:
        with pytest.raises(ValueError, match="engram_n_heads does not match"):
            _prepare_models(work, hf, vm, crop=True)


def test_crop_is_explicit(tmp_path, monkeypatch):
    """The full-model default cannot silently run a declared validation crop."""
    hf, rollout = _exports(tmp_path, monkeypatch, "validation_crop")
    with pytest.raises(ValueError, match="validation_crop"):
        suite._flash_assets(hf, {})
    monkeypatch.setenv("RL_ST_V41_MODE", "validation_crop")
    report = {}
    assert suite._flash_assets(hf, report) == rollout.resolve(), report
    assert report["v41"]["mode"] == "validation_crop", report


def test_v41_mismatch(tmp_path, monkeypatch):
    """Reject incompatible training and inference exports before scheduling Job A."""
    _, rollout = _exports(tmp_path, monkeypatch)
    path = rollout / "config.json"
    config = json.loads(path.read_text())
    config["text_config"]["n_routed_experts"] = 8
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="n_routed_experts mismatch"):
        suite._run(tmp_path, {}, Checks())


def test_v41_runtime_staging(tmp_path, monkeypatch):
    """The selected phase owns all paths, including when inherited shell variables are stale."""
    phase = tmp_path / "phase-2.yaml"
    phase.write_text("model: {}")
    for key in ("HF_MODEL", "VLLM_MODEL", "TRAIN_DATA", "PYTHONPATH", "TORCH_EXTENSIONS_DIR"):
        monkeypatch.setenv(key, "stale")
    work = tmp_path / "phase-2-runtime"

    def prepare(args, check):
        assert check and args[1].endswith("deepseek_v41_runtime.py"), args
        assert args[-2:] == [str(work), str(phase)], args
        assert "HF_MODEL" not in _launch.os.environ and "TRAIN_DATA" not in _launch.os.environ
        (work / "launch.yaml").write_text("prepared: true")

    monkeypatch.setattr(_launch.subprocess, "run", prepare)
    prepared = _launch._prepare_v41(phase)
    assert prepared.parent == tmp_path and yaml.safe_load(prepared.read_text())["prepared"], prepared
    assert _launch.os.environ["PYTHONPATH"].startswith(str(work)), "Missing staged vLLM runtime"


@pytest.mark.parametrize("backend", ["host", "docker"])
def test_v41_launch_paths(tmp_path, monkeypatch, backend):
    """Both backends stage the V4.1 runtime and isolate the inference export."""
    hf, rollout = _exports(tmp_path, monkeypatch)
    monkeypatch.setenv("RL_ST_BACKEND", backend)
    monkeypatch.delenv("ENGRAM_ASSETS", raising=False)
    for key in ("getuid", "getgid"):
        monkeypatch.setattr(suite.os, key, lambda: 1000, raising=False)
    args = suite.runtime.command(suite.FLASH, hf, tmp_path, tmp_path, "image", list(range(8)), 1,
                                 "job", resume_job="A", rollout_model=rollout)
    assert "RL_ST_V41_PREPARE=1" in args and "EP=1" in args, args
    if backend == "docker":
        assert f"{rollout}:/rollout-model:ro" in args, args
