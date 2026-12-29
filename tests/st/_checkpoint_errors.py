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
"""Negative checkpoint tests on a disposable step 2 fixture."""
import json
from pathlib import Path
import re
import shutil
import tempfile
from unittest.mock import patch

from tests.st._transaction_probe import write_event
from tests.st.resume_checks import expected_batch

MARKER = "checkpoint_complete.json"
PROGRESS = "extra_state.json"
PREFLIGHT = {
    1: "Checkpoint directory does not exist:",
    2: "Checkpoint completion manifest is missing:",
    3: "Checkpoint training progress is missing:",
    4: "Checkpoint rank-local state is missing:",
    7: "Unsupported checkpoint schema",
    8: "Checkpoint manifest step and training global_step must match",
    9: "Checkpoint world size does not match",
    10: "Checkpoint rank-local optimizer parallel topology differs",
    11: "Checkpoint optimizer main-parameter precision policy differs",
    12: "Checkpoint Critic ownership does not match",
}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _view(source, target, case):
    """Only preflight reads these views. Never write through a shared path."""
    if case == 1:
        return
    target.mkdir(parents=True)
    omitted = {2: MARKER, 3: PROGRESS, 4: "rank_3"}.get(case)
    for item in source.iterdir():
        if item.name == omitted:
            continue
        dest = target / item.name
        if item.name in (MARKER, PROGRESS):
            shutil.copyfile(item, dest)
        else:
            dest.symlink_to(item.resolve(), target_is_directory=item.is_dir())
    if case < 7:
        return
    file = target / (PROGRESS if case == 8 else MARKER)
    data = _read(file)
    if case == 7:
        data["schema"] += 1
    elif case == 8:
        data["global_step"] += 1
    elif case == 9:
        data["world_size"] *= 2
    elif case == 10:
        data["optimizer_parallel_topology"]["tp"] *= 2
    else:
        field = "optimizer_fp32_main_params" if case == 11 else "critic"
        data[field] = not data[field]
    write_event(file, data)


def _damage(source, target, case):
    """Copy all bytes before changing shards. Unknown layouts stay untested."""
    shutil.copytree(source, target)
    if case == 14:
        (target / "rank_0").rename(target / "swap")
        (target / "rank_1").rename(target / "rank_0")
        (target / "swap").rename(target / "rank_1")
        # Lookup uses the destination rank. Keep the source storage paths inside the metadata intact.
        for dest, origin in ((0, 1), (1, 0)):
            folder = target / f"rank_{dest}"
            metadata = folder / f"{origin}.metadata"
            if metadata.is_file():
                metadata.rename(folder / f"{dest}.metadata")
        return {"swap": [0, 1]}
    folder = target if case in (5, 15) else target / "rank_3"
    shards = [p for p in folder.iterdir() if p.is_file() and p.stat().st_size > 0
              and p.suffix in (".distcp", ".safetensors", ".ckpt", ".bin", ".bytes")]
    if not shards:
        return None
    shard = max(shards, key=lambda p: p.stat().st_size)
    size = shard.stat().st_size
    if case == 15:
        if shard.suffix != ".safetensors":
            return None
        with shard.open("r+b") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length < min(size - 8, 100_000_000):
                return None
            header = json.loads(stream.read(length))
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                start, end = info["data_offsets"]
                if 0 <= start < end <= size - 8 - length:
                    offset = 8 + length + start
                    stream.seek(offset)
                    old = stream.read(1)[0]
                    stream.seek(offset)
                    stream.write(bytes([old ^ 1]))
                    return dict(file=shard.name, tensor=name, offset=offset, size=size, before=old, after=old ^ 1)
        return None
    with shard.open("r+b") as stream:
        stream.truncate(0)
    return {"file": str(shard.relative_to(target)), "original_bytes": size, "remaining_bytes": shard.stat().st_size}


def _attempt(trainer, record, *, preflight_only=False):
    manager = trainer.checkpoints
    try:
        manager.validate_resume()
    except RuntimeError as exc:
        return dict(stage="preflight", error=str(exc))
    if preflight_only:
        return dict(stage="accepted")
    try:
        manager.begin(trainer.state)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        if record.get("begin_returned"):
            raise
        return dict(stage="load", error=str(exc))
    if record["job"] in ("tx-err-control", "tx-err-013"):
        trainer.sampler.set_epoch(trainer.state.epoch)
        iterator = iter(trainer.train_dataloader)
        batch, _ = trainer._next_batch(iterator)
        return dict(stage="loaded", samples=batch["sample_indices"], dp=record["dp"])
    return dict(stage="loaded")


def probe(trainer, record, directory):
    """Never train on a damaged input. Keep the full synchronized exception per rank."""
    manager = trainer.checkpoints
    if record["job"] == "tx-err-meta":
        results = {}
        for case in PREFLIGHT:
            path = directory.parent / "views" / str(case) / "step_2"
            with patch.object(manager, "config", dict(manager.config, load_path=str(path))):
                results[str(case)] = _attempt(trainer, record, preflight_only=True)
        record["results"] = results
    else:
        record["result"] = _attempt(trainer, record)


def classify(case, outcomes):
    """Require eight coherent observations and a fault-specific reason."""
    if len(outcomes) != 8:
        return "INCONCLUSIVE", "missing_rank"
    stages = {item["stage"] for item in outcomes}
    if "loaded" in stages or "accepted" in stages:
        return "FAIL", "unexpected_acceptance"
    reasons = [item.get("error", "") for item in outcomes]
    if case in PREFLIGHT and stages == {"preflight"} and all(PREFLIGHT[case] in e for e in reasons):
        return "PASS", "preflight_rejected"
    integrity = {
        5: r"Checkpoint size mismatch: [^/\\ ]+",
        6: r"Checkpoint size mismatch: rank_3/",
        14: r"Checkpoint (?:file list mismatch on rank [01]|checksum mismatch: rank_[01]/|"
            r"size mismatch: rank_[01]/|rank mismatch for rank [01])",
        15: r"Checkpoint checksum mismatch: [^/\\ ]+\.safetensors",
    }
    if case in integrity and stages == {"preflight"} and all(re.search(integrity[case], e) for e in reasons):
        return "PASS", "preflight_rejected"
    signatures = {
        13: r"(dataloader|dataset|shuffle|sampler).{0,50}(mismatch|incompatible|differs)",
        15: r"model (checksum mismatch|digest mismatch|integrity check failed)",
    }
    if case in signatures and len(stages) == 1 and stages <= {"load", "preflight"}:
        if all(re.search(signatures[case], e, re.I) for e in reasons):
            return "PASS", outcomes[0]["stage"] + "_rejected"
    if case in (5, 6) and stages == {"load"}:
        pattern = (r"EOFError|unexpected end|short read|truncat|invalid header|header too small|"
                   r"failed finding central directory|ran out of input|invalid load key|"
                   r"file is too small|not a ZIP archive|failed reading zip archive")
        if all(re.search(pattern, e, re.I) for e in reasons):
            return "PASS", "load_rejected"
    if case == 14 and stages == {"load"} and all(
            re.search(r"rank mismatch|wrong rank|shape mismatch|size mismatch|rank-local state.*incompatible",
                      e, re.I) for e in reasons):
        return "PASS", "load_rejected"
    return "INCONCLUSIVE", "unattributed_error"


def _records(path):
    result = []
    for rank in range(8):
        rec = _read(path / f"rank_{rank}.json")
        if rec["rank"] != rank or rec["job"] != path.name or not rec["closed"]:
            raise AssertionError(f"Invalid rank evidence in {path}")
        result.append(rec)
    return result


def _control(root, phase, source, checks):
    records = _records(phase("tx-err-control", source))
    checks.equal("control.dp", list(range(8)), sorted(rec["dp"] for rec in records))
    for rec in records:
        rank = rec["rank"]
        saved = _read(root / "tx-retry" / f"saved-{rank}.json")
        path = f"control.rank_{rank}"
        checks.equal(path + ".stage", "loaded", rec["result"]["stage"])
        if rec["result"]["stage"] != "loaded":
            raise AssertionError("Clean checkpoint failed to load")
        checks.equal(path + ".identity", [rank, rec["dp"], 2], [saved["rank"], saved["dp"], saved["step"]])
        checks.equal(path + ".probe", True, rec["probe_neutral"])
        checks.equal(path + ".S0-S1", saved["state"], rec["S1"])
        checks.equal(path + ".S1-S2", rec["S1"], rec["S2"])
        checks.equal(path + ".samples", expected_batch(3, rec["dp"])[1], rec["result"]["samples"])
    if checks.status != "PASS":
        raise AssertionError("Clean checkpoint control failed")
    return records


def _evaluate(case, records, control):
    if case in PREFLIGHT:
        return classify(case, [rec["results"][str(case)] for rec in records])
    outcomes = [rec["result"] for rec in records]
    if all(item["stage"] == "loaded" for item in outcomes):
        if case == 13:
            if any(rec["dp"] != ref["dp"] for rec, ref in zip(records, control)):
                return "INCONCLUSIVE", "dp_changed"
            if any(rec["result"]["samples"] != ref["result"]["samples"] for rec, ref in zip(records, control)):
                return "FAIL", "silent_sample_drift"
            return "INCONCLUSIVE", "shuffle_change_not_observed"
        if any(rec["S1"] != ref["S1"] for rec, ref in zip(records, control)):
            return "FAIL", "silent_state_drift"
        if case == 14:
            return "INCONCLUSIVE", "swapped_states_indistinguishable"
    return classify(case, outcomes)


def run_errors(group, root, phase, source, checks, report):
    """Run one clean control, batch the metadata cases and isolate potentially destructive loads."""
    control = _control(root, phase, source, checks)
    results = report["cases"] = {}

    def record(case, verdict):
        status, reason = verdict
        label = f"ERR-{case:03d}"
        results[label] = dict(status=status, reason=reason)
        print(label, status, reason, flush=True)
        if status == "FAIL":
            checks.errors.append(f"{label} {reason}")
        elif status != "PASS":
            checks.missing.append(f"{label} {reason}")

    if group in ("err-meta", "err-all"):
        for case in PREFLIGHT:
            _view(source, root / "views" / str(case) / "step_2", case)
        ranks = _records(phase("tx-err-meta", source))
        for case in PREFLIGHT:
            record(case, _evaluate(case, ranks, control))
    for case in (5, 6, 13, 14, 15):
        if group not in ("err-all", "err-load", f"err-{case:03d}"):
            continue
        with tempfile.TemporaryDirectory(dir=root) as work:
            target = source
            job = f"tx-err-{case:03d}"
            if case != 13:
                target = Path(work) / "step_2"
                mutation = _damage(source, target, case)
                if not mutation:
                    record(case, ("INCONCLUSIVE", "unknown_shard_format"))
                    continue
                report.setdefault("mutations", {})[job] = mutation
            ranks = _records(phase(job, target))
            verdict = _evaluate(case, ranks, control)
            if verdict == ("PASS", "load_rejected"):
                verdict = ("FAIL", "rejected_only_after_preflight")
            record(case, verdict)
