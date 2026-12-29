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
"""Single-host 4L8E checkpoint crash tests. Run as a dedicated Linux process."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import uuid

import yaml

from hyper_rl.config.deepseek_v41 import checkpoint_text, configure_engram_plan, validate_deepseek_v41_parallel
from hyper_rl.trainer.checkpoint_integrity import CHECKPOINT_SCHEMA
from tests.st import st_runtime as runtime
from tests.st._transaction_supervisor import isolate, supervise
from tests.st.checkpoint_resume import FLASH, _flash_assets, _identity, prepare_job
from tests.st.resume_checks import Checks, digest

CASES = {
    "first": ("TXN-001", 2, "after_model"),
    "fallback": ("TXN-002", 4, "before_rank0_runtime"),
    "overwrite": ("TXN-003", 4, "overwrite_invalidated"),
    "post": ("TXN-004", 4, "after_replace"),
}
ERROR_GROUPS = ("err-meta", "err-load", "err-all", "err-005", "err-006", "err-013", "err-014", "err-015")
MARKER = "checkpoint_complete.json"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _require(ok, message):
    if not ok:
        raise AssertionError(message)


def _marker(data, step):
    _require((data["step"], data["world_size"], data["schema"]) == (step, 8, CHECKPOINT_SCHEMA),
             f"Wrong completion manifest at step {step}")


def _complete(path, step):
    _require((path / MARKER).is_file(), f"Missing committed checkpoint {path}")
    _marker(_read(path / MARKER), step)
    _require(_read(path / "extra_state.json")["global_step"] == step, f"Bad progress at {path}")
    for rank in range(8):
        _require((path / f"rank_{rank}").is_dir(), f"Missing rank {rank} at {path}")


def _boundary(case, directory, hit):
    _, step, point = CASES[case]
    target = directory / "checkpoints" / f"step_{step}"
    committed = case == "post"
    _require((hit["job"], hit["step"], hit["point"], hit["rank"], hit["committed"]) ==
             ("tx-" + case, step, point, 0, committed), "Unexpected injection point")
    _require(target.is_dir() and (target / MARKER).exists() == committed, "Wrong marker after SIGKILL")
    if case == "first":
        _require(not list(target.parent.glob(f"step_*/{MARKER}")), "Unexpected earlier commit")
        _require(any(p.is_file() and p.stat().st_size for p in target.rglob("*")), "No saved model files")
        _require(not list(target.glob("rank_*")), "First runtime write already started")
    if case == "fallback":
        _require(not (target / "rank_0").exists() and
                 all((target / f"rank_{r}").is_dir() for r in range(1, 8)), "Expected partial runtime")
    if case == "overwrite":
        _marker(_read(directory / "old-marker.json"), step)
    if committed:
        _complete(target, step)
    return target


def _rejected(directory, target):
    for rank in range(8):
        expected = dict(rank=rank, marker=str(target / MARKER), reason="missing_manifest")
        _require(_read(directory / f"reject-{rank}.json") == expected, f"Wrong rejection on rank {rank}")


def _restored(checks, directory, source, step):
    ranks = []
    for rank in range(8):
        path = f"restore.rank_{rank}"
        saved = _read(source / f"saved-{rank}.json")
        rec = _read(directory / f"rank_{rank}.json")
        ranks.append(rec)
        checks.equal(path + ".source", [rank, step, rec["dp"]], [saved["rank"], saved["step"], saved["dp"]])
        checks.equal(path + ".job", ["tx-restore", rank, 10, True, True, True],
                     [rec["job"], rec["rank"], rec["max_steps"], rec["closed"], rec["probe_neutral"],
                      rec["lr_changed"]])
        checks.equal(path + ".progress", step, saved["state"]["progress"]["global_step"])
        checks.equal(path + ".S0-S1", saved["state"], rec["S1"])
        checks.equal(path + ".S1-S2", rec["S1"], rec["S2"])
        for key in ("model", "optimizer", "scheduler", "dataloader", "cpu_rng", "device_rng", "progress", "next_rng"):
            if not saved["state"].get(key):
                checks.missing.append(path + "." + key)
        checks.equal(path + ".fp32", saved["fp32"], rec["fp32"])
        checks.equal(path + ".publication", [step, True], rec["publication"])
        checks.equal(path + ".saves", list(range(step + 2, 11, 2)), rec["saves"])
        checks.equal(path + ".steps", list(range(step + 1, 11)), [row["step"] for row in rec["steps"]])
        starts = [step] + [i for i in (3, 6, 9) if i > step]
        checks.diagnostics(path, rec, iterator_steps=starts)
        lr = saved["lr"]
        for row in rec["steps"]:
            checks.step(path, row, rec["dp"])
            if row["lr"]:
                checks.equal(f"{path}.LR.{row['step']}", lr, row["lr"][0])
            lr = row["after_lr"]
    checks.equal("DP owners", list(range(8)), sorted(rec["dp"] for rec in ranks))
    for key in ("adam_advanced", "updated"):
        checks.equal(key, True, any(rec[key] for rec in ranks))
    for current in range(step + 2, 11, 2):
        _complete(directory / "checkpoints" / f"step_{current}", current)


def _run(case, root, report, checks):
    model, data, image, devices = runtime.resources(FLASH)
    rollout = _flash_assets(model, report)
    timeout = int(os.environ.get("RL_ST_TIMEOUT", "3600"))
    if timeout <= 0 or not runtime.host_runner():
        raise ValueError("Set a positive RL_ST_TIMEOUT and RL_ST_BACKEND=host")
    report.update(devices=devices, model=str(model), data=str(data), timeout=timeout)

    def phase(job, source=None, *, crash=False):
        directory = root / job
        directory.mkdir()
        number = len(report["jobs"]) + 1
        port, master = runtime.available_port(), runtime.available_port()
        while port == master:
            master = runtime.available_port()
        config = prepare_job(job, port, model, data, root, rollout)
        config["train"]["max_steps"] = 10
        if job == "tx-err-013":
            config["data"]["shuffle"] = False
        if source:
            config["train"]["checkpoint"]["load_path"] = str(source)
        configure_engram_plan(config["train"], checkpoint_text(model))
        validate_deepseek_v41_parallel(config, str(model))
        (root / f"phase-{number}.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        details = dict(phase=number, config=digest(config), ports=[master, port])
        report["jobs"][job] = details
        print(f"{root.name} phase {number} {job}", flush=True)
        args = runtime.command(FLASH, model, data, root, image, devices, number, root.name,
                               master_port=master, resume_job=job, rollout_model=rollout)
        supervise(args, runtime.ROOT, root / f"phase-{number}.log", timeout, details,
                  directory / "hit.json" if crash else None)
        for used in details["ports"]:
            with socket.socket() as listener:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind(("127.0.0.1", used))
        prepared = yaml.safe_load((root / f"phase-{number}.prepared.yaml").read_text(encoding="utf-8"))
        for key in ("train", "data"):
            _require(config[key] == prepared[key], f"{job} changed {key} configuration")
        return directory

    if case in ERROR_GROUPS:
        from tests.st._checkpoint_errors import run_errors
        fixture = phase("tx-retry")
        source = fixture / "checkpoints/step_2"
        _complete(source, 2)
        before = _identity(source)
        report["load_path"] = str(source)
        try:
            run_errors(case, root, phase, source, checks, report)
        finally:
            _require(_identity(source) == before, "Negative test modified its source")
        return

    original = phase("tx-" + case, crash=True)
    hit = report["fault"] = _read(original / "hit.json")
    _require(hit["pid"] in report["jobs"][original.name]["killed_children"],
             "No SIGKILL evidence for the rank holding the checkpoint boundary")
    target = _boundary(case, original, hit)
    previous = original / "checkpoints/step_2"
    if case != "first":
        _complete(previous, 2)
        _require(_read(original / "identity.json") == _identity(previous), "Previous checkpoint modified")
    if case != "post":
        _rejected(phase("tx-reject", target), target)
        _require(not (target / MARKER).exists(), "Invalid checkpoint acquired a marker")
    source = original
    if case == "first":
        source = phase("tx-retry")
        for rank in range(8):
            rec = _read(source / f"rank_{rank}.json")
            checks.equal(f"retry.{rank}", [rank, True, [1, 2], [2]],
                         [rec["rank"], rec["closed"], [row["step"] for row in rec["steps"]], rec["saves"]])
    step = 4 if case == "post" else 2
    checkpoint = source / "checkpoints" / f"step_{step}"
    _complete(checkpoint, step)
    report["load_path"] = str(checkpoint)
    before = _identity(checkpoint)
    restored = phase("tx-restore", checkpoint)
    _require(before == _identity(checkpoint), "Restore modified the source")
    _require(_read(source / "identity.json") == _identity(source / "checkpoints/step_2"), "Step 2 changed")
    _restored(checks, restored, source, step)


def run(case):
    """Keep all artifacts in a fresh directory and never discover external checkpoints."""
    label = case if case in ERROR_GROUPS else f"txn-{case}"
    root = Path(os.environ["RL_ST_RESULT_ROOT"]).resolve() / f"{label}-{uuid.uuid4().hex[:12]}"
    root.mkdir(mode=0o700, parents=True)
    print(root, flush=True)
    report = dict(case="ERR" if case in ERROR_GROUPS else CASES[case][0], jobs={}, status="FAIL")
    checks = Checks()
    try:
        report["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=runtime.ROOT,
                                                   text=True, timeout=10).strip()
        _run(case, root, report, checks)
        report["status"] = checks.status
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as exc:
        report.update(status="FAIL" if checks.errors else "INCONCLUSIVE", reason=str(exc))
    except BaseException as exc:
        report.update(reason=f"{type(exc).__name__} {exc}")
        raise
    finally:
        report.update(checks=checks.count, errors=checks.errors, missing=checks.missing)
        (root / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        lines = [f"# {report['case']} {case} {report['status']}", "", report.get("commit", ""), "",
                 f"Checks {checks.count}", "", str(report.get("fault", "")), "", report.get("load_path", ""), ""]
        for key, outcome in sorted(report.get("cases", {}).items()):
            lines.append(f"- {key} {outcome['status']} {outcome['reason']}")
        for job, info in report["jobs"].items():
            lines.append(f"- [{job}](phase-{info['phase']}.log) exit {info.get('exit')}")
        lines.extend(["", report.get("reason", ""), *checks.errors, *checks.missing])
        (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(report["status"], root / "report.md", flush=True)
    _require(report["status"] == "PASS", f"See {root / 'result.json'}")


def _terminate(signum, frame):
    raise InterruptedError(f"Supervisor received signal {signum}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[*CASES, "all", *ERROR_GROUPS])
    selected = parser.parse_args().case
    os.environ["RL_ST_REQUIRED"] = "1"
    isolate()
    signal.signal(signal.SIGTERM, _terminate)
    for name in CASES if selected == "all" else [selected]:
        run(name)
