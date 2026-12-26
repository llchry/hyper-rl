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
"""Explicit single-node V4.1 Flash or Qwen3 F/N acceptance."""

import json
import os
import socket
from pathlib import Path
import subprocess
import tempfile
import uuid

import pytest
import yaml

from hyper_rl.config.deepseek_v41 import checkpoint_text, configure_engram_plan, validate_deepseek_v41_parallel
from tests.common.mark_utils import arg_mark
from tests.st import st_runtime as runtime
from tests.st.resume_checks import Checks, digest
from tests.st.st_cases import Case, EXAMPLES

FLASH = Case("deepseek-v41-flash-resume-8npu", family="deepseek_v41", dp_shard=8)
QWEN = Case("checkpoint-resume-8npu", dp_shard=8)
SOURCES = {"B": "A", "D": "C"}


def resolve_4l8e_hf(hf, rollout, output, *, allow_legacy=False):
    """Stage only the missing crop declaration for a user-confirmed legacy 4L8E export."""
    hf, rollout, output = hf.resolve(), rollout.resolve(), output.resolve()
    config = json.loads((hf / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    for directory in (hf, rollout):
        if output.is_relative_to(directory):
            raise ValueError(f"Keep results outside {directory}")
        spec = checkpoint_text(directory)
        if (spec["num_hidden_layers"], spec["n_routed_experts"]) != (4, 8):
            raise ValueError(f"Expected 4L8E in {directory}")
        raw = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        for section in (raw, raw.get("text_config", {})):
            if "v41_model_mode" in section and section["v41_model_mode"] != "validation_crop":
                raise ValueError(f"Conflicting v41_model_mode in {directory}. Refusing to override it.")
    if "v41_model_mode" in text:
        return hf

    sibling = hf.parent / "hf"
    hint = ""
    if hf == rollout and sibling != hf and (sibling / "config.json").is_file():
        hint = f" Found {sibling}/config.json. Check whether RL_ST_MODEL should point to {sibling}."
    if not allow_legacy:
        raise ValueError(
            f"Missing v41_model_mode in {hf}/config.json.{hint} "
            "Only for confirmed legacy 4L8E training exports, set RL_ST_ALLOW_LEGACY_4L8E=1."
        )
    if (config.get("model_type") not in ("deepseek_v4", "deepseek_v41")
            or "DeepseekV41ForCausalLM" not in config.get("architectures", [])):
        raise ValueError("Expected DeepseekV41ForCausalLM training export")
    # Keep a separate config for the whole job. The original vLLM export stays untouched.
    view = Path(tempfile.mkdtemp(prefix="legacy-4l8e-hf-", dir=output))
    text["v41_model_mode"] = "validation_crop"
    if text is not config:
        config["v41_model_mode"] = "validation_crop"
    (view / "config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    for item in hf.iterdir():
        if item.name not in ("config.json", "__pycache__"):
            (view / item.name).symlink_to(item, target_is_directory=item.is_dir())
    return view


def _flash_assets(model, report):
    """Require paired exports and prevent accidentally accepting a crop as a full run."""
    if not os.environ.get("VLLM_MODEL"):
        pytest.fail("Set VLLM_MODEL to the matching DeepSeek V4.1 Flash vLLM export")
    rollout = Path(os.environ["VLLM_MODEL"]).resolve()
    for path in (model, rollout):
        if not (path / "tokenizer.json").is_file() or not any(path.glob("*.safetensors")):
            pytest.fail(f"Expected tokenizer.json and model safetensors in {path}")
    text = checkpoint_text(model)
    mode = text.get("v41_model_mode", "full")
    expected = os.getenv("RL_ST_V41_MODE", "full")
    if expected not in ("full", "validation_crop") or mode != expected:
        raise ValueError(f"Requested {expected}, HF v41_model_mode={mode}. Check RL_ST_V41_MODE")
    report["v41"] = dict(mode=mode, declared="v41_model_mode" in text,
                         identity=text.get("_name_or_path") or model.name,
                         runtime=os.getenv("DEEPSEEK_V41_RUNTIME") or ("native" if mode == "full" else "compat"),
                         layers=text["num_hidden_layers"], experts=text["n_routed_experts"],
                         engram_layers=text.get("engram_layer_ids"),
                         rollout=str(rollout), hf_config=digest(text), rollout_config=digest(checkpoint_text(rollout)))
    if os.getenv("RL_ST_ORIGINAL_4L8E_HF"):
        report["v41"].update(declared=False, original_hf=os.environ["RL_ST_ORIGINAL_4L8E_HF"],
                             mode_source="legacy_4l8e_override")
    return rollout


def prepare_job(job, port, model, data, root, rollout_model=None):
    """Preserve a four-step LR horizon even for the job stopping after step two."""
    recipe = EXAMPLES / "gsm8k/configs" / (
        "deepseek_v41_tiny_gsm8k_8npu.yaml" if rollout_model else "qwen3_4b_gsm8k_native_50step.yaml"
    )
    config = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    config["model"].update(weights_path=str(model), tokenizer_path=str(model))
    config["data"].update(train_path=str(data / "train.parquet"), test_path=str(data / "test.parquet"),
                          max_train_samples=48, shuffle=True, num_workers=0)
    config["evaluation"].update(enabled=False, at_end=False, before_train=False)
    config["rollout"]["vllm"].update(port=port, enforce_eager=True, max_num_seqs=16)
    if rollout_model:
        config["rollout"]["vllm"]["model_path"] = str(rollout_model)
        config["logging"]["experiment_name"] = "deepseek_v41_flash_resume"
    config["logging"].update(log_samples=0)
    config["logging"]["wandb"]["directory"] = str(root / job / "wandb")
    train = config["train"]
    train.update(prompt_batch_size=2, response_mini_batch_size=2 * config["rollout"]["num_return_sequences"],
                 max_steps=4, seed=42)
    train["optimizer"].update(fp32_main_params=True, lr_warmup_ratio=0.5, lr_decay_style="linear")
    source = str(root / SOURCES[job] / "checkpoints/step_2") if job in SOURCES else None
    train["checkpoint"].update(save_steps=2, save_final=False, verify_reload=False,
                               output_dir=str(root / job / "checkpoints"), load_path=source)
    return config


def _identity(directory):
    """Detect writes to any source shard, including rewrites with the same byte length."""
    return {str(p.relative_to(directory)): [p.stat().st_size, p.stat().st_mtime_ns]
            for p in directory.rglob("*") if p.is_file()}


def _report(output, report, checks):
    records = [rec for job in report["jobs"].values() for rec in job.get("diagnostics", {}).values()]
    layouts = [rec["fp32"] for rec in records]
    coverage = {
        "native_only_records": sum(bool(layout.get("native_only")) for layout in layouts),
        "independent_fp32": "OBSERVED" if any(layout.get("independent") for layout in layouts) else "NOT_COVERED",
        "controlled_rng_records": sum(bool(rec.get("rng_control")) for rec in records),
    }
    report.update(checks=checks.count, errors=checks.errors, missing=checks.missing, coverage=coverage)
    (output / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Checkpoint resume 1A", "", f"**{report['status']}**", "",
             "FORK-001–004 / INT-001 / DATA-002,003,005 / RNG / POLICY / VALID",
             "", f"Recipe: {report.get('recipe', 'unresolved')}", "",
             f"V4.1 metadata: {report.get('v41', 'n/a')}", "",
             "GRPO functional recovery only. Numerical parity and Replay are untested.",
             "", f"Commit `{report.get('commit', 'unknown')}`", "", "## Jobs", ""]
    for name, details in report["jobs"].items():
        lines.append(f"- [{name} log](phase-{details['phase']}.log) · {details['status']}")
    lines.extend(["", "## Coverage", "",
                  f"- Native FP32 records: {coverage['native_only_records']}/{len(records)}",
                  f"- Independent FP32 master parameters: {coverage['independent_fp32']}",
                  f"- Controlled RNG records (C/D): {coverage['controlled_rng_records']}/16",
                  "- A/B use natural training. C advances CPU and device RNG before saving step 2.",
                  "", "## Findings", ""])
    for finding in checks.errors + checks.missing + ([report["reason"]] if "reason" in report else []):
        lines.append(f"- {finding}")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run(output, report, checks):
    recipe = os.getenv("RL_ST_RESUME_MODEL", "deepseek_v41_flash")
    if recipe not in ("deepseek_v41_flash", "qwen3"):
        raise ValueError("RL_ST_RESUME_MODEL must be deepseek_v41_flash or qwen3")
    report["recipe"] = recipe
    case = FLASH if recipe == "deepseek_v41_flash" else QWEN
    model, data, image, devices = runtime.resources(case)
    rollout = _flash_assets(model, report) if case == FLASH else None
    if rollout:
        probe = prepare_job("A", 18501, model, data, output, rollout)
        validate_deepseek_v41_parallel(probe, str(model))
    rollout_path = rollout if runtime.host_runner() or not rollout else Path("/rollout-model")
    if rollout:
        print(f"DeepSeek V4.1 requested Flash, verify export identity: {report['v41']}", flush=True)
    timeout = int(os.environ.get("RL_ST_TIMEOUT", "3600"))
    if timeout <= 0:
        raise ValueError("RL_ST_TIMEOUT must be positive")
    report.update(model=str(model), data=str(data), devices=devices, image=image or "host")
    paths = (model, data, output) if runtime.host_runner() else (Path("/model"), Path("/data"), Path("/results"))
    jobs = {}
    originals = {}
    for phase, job in enumerate("ABCD", 1):
        directory = output / job
        directory.mkdir()
        rollout_port = runtime.available_port()
        master_port = runtime.available_port()
        while master_port == rollout_port:
            master_port = runtime.available_port()
        config = prepare_job(job, rollout_port, *paths, rollout_model=rollout_path)
        if rollout:
            configure_engram_plan(config["train"], checkpoint_text(model))
        (output / f"phase-{phase}.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        name = f"resume-{output.name[-10:]}-{phase}"
        args = runtime.command(case, model, data, output, image, devices, phase, name,
                               master_port=master_port, resume_job=job, rollout_model=rollout)
        details = {"phase": phase, "config": digest(config), "status": "RUNNING",
                   "ports": [master_port, rollout_port]}
        report["jobs"][job] = details
        _report(output, report, checks)
        try:
            runtime.execute(args, output, phase, name, timeout, image)
            for port in details["ports"]:
                with socket.socket() as listener:
                    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    listener.bind(("127.0.0.1", port))
        except (AssertionError, OSError, subprocess.SubprocessError):
            details["status"] = "FAILED"
            raise
        if rollout:
            prepared = yaml.safe_load((output / f"phase-{phase}.prepared.yaml").read_text(encoding="utf-8"))
            details["prepared_config"] = digest(prepared)
            checks.equal(job + ".prepared.train", config["train"], prepared["train"])
            checks.equal(job + ".prepared.data", config["data"], prepared["data"])
        records = {}
        for rank in range(8):
            path = directory / f"rank_{rank}.json"
            if path.exists():
                records[rank] = json.loads(path.read_text(encoding="utf-8"))
        details["diagnostics"] = {
            rank: dict(
                cpu_changes=[(event["step"], event["event"]) for event in rec.get("cpu_trace", [])
                             if event["changed"]],
                adam=[item["status"] for item in rec.get("adam", [])],
                rng_used=rec.get("rng_used"), rng_control=rec.get("rng_control"),
                fp32={key: value for key, value in rec.get("fp32", {}).items() if key != "bindings"},
            ) for rank, rec in records.items()
        }
        jobs[job] = records
        checks.job(job, records)
        rows = [row for record in records.values() for row in record.get("steps", [])]
        details["counts"] = dict(prompts=sum(len(row.get("samples", [])) for row in rows),
                                 responses=sum(row.get("responses", 0) for row in rows),
                                 tokens=sum(row.get("valid_tokens", 0) for row in rows))
        if job in SOURCES:
            source = SOURCES[job]
            checks.pair("F" if job == "B" else "N", jobs[source], records)
            checks.equal(job + ".source", originals[source], _identity(output / source / "checkpoints/step_2"))
        else:
            checkpoint = directory / "checkpoints/step_2"
            originals[job] = _identity(checkpoint)
            checks.equal(job + ".HF", False, (checkpoint / "hf").exists())
            saved = yaml.safe_load((checkpoint / "resolved_config.yaml").read_text(encoding="utf-8"))
            checks.equal(job + ".horizon", 4, saved["train"]["max_steps"])
        details["status"] = "EXITED"
    report["status"] = checks.status


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards",
          essential_mark="essential")
def test_checkpoint_resume(monkeypatch):
    """Feature: DeepSeek V4.1 Flash and Qwen3 checkpoint resume.

    Description: execute A/B fork and C/D normal restart on the same eight devices.
    Expectation: all ranks restore the committed state and complete real updates.
    """
    monkeypatch.setenv("RL_ST_REQUIRED", "1")
    root = Path(os.environ.get("RL_ST_RESULT_ROOT", str(runtime.DEFAULT_RESULT_ROOT))).resolve()
    output = root / f"resume-{uuid.uuid4().hex[:10]}"
    output.mkdir(parents=True)
    print(f"Resume evidence: {output}")
    report = {"run": output.name, "jobs": {}, "status": "RUNNING"}
    checks = Checks()
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=runtime.ROOT, capture_output=True,
                             timeout=10, check=False, text=True)
        if git.returncode:
            checks.missing.append("commit")
        report["commit"] = git.stdout.strip()
        _run(output, report, checks)
    except (KeyError, FileNotFoundError) as error:
        report.update(status="INCONCLUSIVE", reason=str(error))
        raise
    except (pytest.fail.Exception, OSError) as error:
        report.update(status="BLOCKED", reason=str(error))
        raise
    except (AssertionError, subprocess.SubprocessError, ValueError) as error:
        report.update(status="FAIL", reason=str(error))
        raise
    finally:
        _report(output, report, checks)
    assert report["status"] == "PASS", f"Functional resume {report['status']}, see {output / 'report.md'}"
