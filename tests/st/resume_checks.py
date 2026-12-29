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
"""Host-side checks for four sequential DP8 jobs. No training dependencies."""

from __future__ import annotations

import hashlib
import json
import math
import random


def reload_comparison(left, right, versions, atol):
    """Compare two masked outputs from the fixed greedy probe without accepting empty traces."""
    errors = []
    if (left["version"], right["version"]) != versions:
        errors.append("version")
    if left["tokens"] != right["tokens"]:
        errors.append("tokens")
    count = sum(left["mask"])
    if not count or left["mask"] != right["mask"]:
        errors.append("mask")
    a, b = left["logprobs"], right["logprobs"]
    delta = []
    if len(a) != count or len(b) != count or not all(map(math.isfinite, a + b)):
        errors.append("invalid_logprobs")
    else:
        delta = [abs(x - y) for x, y in zip(a, b)]
        if any(d > atol for d in delta):
            errors.append("atol")
    return dict(errors=errors, max_abs=max(delta, default=None), abs_diff=delta,
                over_atol=[i for i, d in enumerate(delta) if d > atol])


def digest(value):
    """Hash JSON evidence without rounding floating point state."""
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def expected_batch(step, dp_rank, *, size=48, world=8, batch=2, seed=42):
    """Predict the consumed indices independently of the live DataLoader."""
    batches = size // world // batch
    if not batches or step < 1 or not 0 <= dp_rank < world:
        raise ValueError("Invalid sampler dimensions or step")
    epoch, offset = divmod(step - 1, batches)
    order = list(range(size))
    random.Random(seed + epoch).shuffle(order)
    start = offset * world * batch + dp_rank
    return epoch, [order[start + i * world] for i in range(batch)]


def _has_field(tree, name):
    if isinstance(tree, dict):
        return any((key in (name, repr(name)) and value is not None and value != {})
                   or _has_field(value, name) for key, value in tree.items())
    if isinstance(tree, list):
        return any(_has_field(item, name) for item in tree)
    return False


class Checks:
    """Keep failures separate from unavailable evidence, with paths to the first differences."""

    def __init__(self):
        self.errors = []
        self.missing = []
        self.count = 0

    @property
    def status(self):
        """An observed error takes priority over gaps in other checks."""
        if self.errors:
            return "FAIL"
        return "INCONCLUSIVE" if self.missing or not self.count else "PASS"

    def equal(self, path, expected, actual):
        """Compare typed values recursively. Missing rank records never count as a match."""
        if expected is None or actual is None:
            self.missing.append(path)
            return
        self.count += 1
        if type(expected) is not type(actual):
            self.errors.append(path)
        elif isinstance(expected, dict):
            if expected.keys() != actual.keys():
                self.errors.append(path + ".keys")
            for key in sorted(expected.keys() & actual.keys()):
                if expected[key] is None and actual[key] is None:
                    continue
                self.equal(f"{path}.{key}", expected[key], actual[key])
        elif isinstance(expected, list):
            if len(expected) != len(actual):
                self.errors.append(path + ".length")
            for index, (left, right) in enumerate(zip(expected, actual)):
                if left is None and right is None:
                    continue
                self.equal(f"{path}[{index}]", left, right)
        elif expected != actual:
            self.errors.append(path)

    def controlled_rng(self, path, source, resumed):
        """Require a distinguishable checkpoint and a real restore for each generator."""
        control = source.get("rng_control") or {}
        restart = resumed.get("rng_control") or {}
        snapshots = (control.get("before"), control.get("advanced"), restart.get("pre_load"),
                     source["S0"], resumed["S2"])
        for key in ("cpu_rng", "device_rng"):
            label = f"{path}.VALID-004.{key}"
            for field in ("state", "next"):
                values = [item or {} for item in snapshots]
                if field == "next":
                    values = [item.get("next_rng") or {} for item in values]
                before, advanced, start, saved, restored = (v.get(key) for v in values)
                if not all((before, advanced, start, saved, restored)):
                    self.missing.append(f"{label}.{field}.evidence")
                    continue
                self.equal(f"{label}.{field}.advanced", True, before != advanced)
                self.equal(f"{label}.{field}.saved", advanced, saved)
                if start == saved:
                    self.missing.append(f"{label}.{field}.indistinguishable")
                self.equal(f"{label}.{field}.restored", saved, restored)

    def diagnostics(self, path, record, *, iterator_steps=None):
        """Keep attribution separate from the strict cross-job state checks."""
        trace = record.get("cpu_trace", [])
        events = [item["event"] for item in trace]
        required = ["begin.after", "iter.before", "iter.after", "next.before", "next.after", "generate.before"]
        if record["job"] in ("B", "D", "tx-restore"):
            required[1:1] = ["publish.before", "publish.after"]
        if (events[:len(required)] != required
                or events.count("generate.before") != len(record["steps"])
                or events.count("iter.before") != events.count("iter.after")):
            self.missing.append(path + ".RNG.trace")
        starts = [i for i, event in enumerate(events) if event == "iter.before"]
        expected = iterator_steps or {"A": [0, 3], "B": [2, 3], "C": [0], "D": [2, 3]}[record["job"]]
        if [trace[i].get("step") for i in starts] != expected:
            self.missing.append(path + ".RNG.iterator_coverage")
        for i in starts:
            label = f"{path}.RNG.iterator_{i}"
            if (i + 1 >= len(trace) or events[i + 1] != "iter.after"
                    or trace[i].get("step") != trace[i + 1].get("step")
                    or not trace[i].get("sha256") or not trace[i + 1].get("sha256")):
                self.missing.append(label)
                continue
            self.equal(label, trace[i]["sha256"], trace[i + 1]["sha256"])
        updates = record.get("adam", [])
        if not updates or len(updates) != sum(len(row["lr"]) for row in record["steps"]):
            self.missing.append(path + ".Adam.observations")
        for index, update in enumerate(updates):
            status = update["status"]
            if status == "zero_moment":
                # A shard can legitimately have no active gradients. Require a witness across ranks.
                continue
            if status == "unknown":
                self.missing.append(f"{path}.Adam.{index}.{status}")
            elif status != "advanced":
                self.errors.append(f"{path}.Adam.{index}.{status}")
        layout = record.get("fp32")
        if not layout:
            self.missing.append(path + ".FP32.layout")
            return
        if layout["invalid"] or layout["unresolved"] or layout["extra"]:
            self.missing.append(path + ".FP32.mapping")
        if layout["independent"] > layout["exported"]:
            self.errors.append(path + ".FP32.missing_export")
        if any(not item["matches"] for item in layout["bindings"].values()):
            self.errors.append(path + ".FP32.export_mismatch")
        if layout["native_only"]:
            direct = layout["direct"]
            expected = {"torch.float32": direct}
            if (direct <= 0 or layout["model_dtypes"] != expected or layout["optimizer_dtypes"] != expected
                    or layout["independent"] or layout["exported"] or layout["bindings"]):
                self.errors.append(path + ".FP32.inconsistent_native")
        elif not layout["independent"]:
            self.missing.append(path + ".FP32.unconfirmed")
        elif layout["independent"] != len(layout["bindings"]) or layout["exported"] != layout["independent"]:
            self.errors.append(path + ".FP32.binding_count")

    def job(self, name, ranks, *, world=8):
        """Enforce evidence completeness, non-trivial training and expected DP ownership."""
        steps = {"A": [1, 2, 3, 4], "B": [3, 4], "C": [1, 2], "D": [3, 4]}[name]
        owners = []
        for rank in range(world):
            path = f"{name}.rank_{rank}"
            record = ranks.get(rank)
            if not record:
                self.missing.append(path)
                continue
            try:
                self.equal(path + ".rank", rank, record["rank"])
                if not record.get("hardware") or not record.get("versions"):
                    self.missing.append(path + ".environment")
                self.equal(path + ".job", name, record["job"])
                self.equal(path + ".closed", True, record["closed"])
                self.equal(path + ".N", 4, record["max_steps"])
                self.equal(path + ".steps", steps, [row["step"] for row in record["steps"]])
                self.equal(path + ".saves", [i for i in steps if i % 2 == 0], record["saves"])
                owners.append(record["dp"])
                self.diagnostics(path, record)
                for row in record["steps"]:
                    self.step(path, row, record["dp"], world=world)
                if name in ("B", "D"):
                    self.equal(path + ".publication", [2, True], record["publication"])
                    self.equal(path + ".S1-S2", record["S1"], record["S2"])
                # A/B stay unmodified. Nontrivial CPU and device restoration is mandatory in C/D.
                if not isinstance(record.get("rng_used"), bool):
                    self.missing.append(path + ".rng_used")
                for key in ("updated", "adam_advanced"):
                    if not isinstance(record.get(key), bool):
                        self.missing.append(path + "." + key)
                self.equal(path + ".VALID-006", True, record["lr_changed"])
                self.equal(path + ".VALID-010", True, record["probe_neutral"])
                self.equal(path + ".epoch", 0 if name == "C" else 1, record["steps"][-1]["epoch"])
            except (KeyError, IndexError, TypeError) as error:
                self.missing.append(f"{path}: {error}")
        if len(owners) == world:
            self.equal(name + ".dp", list(range(world)), sorted(owners))
            for key in ("updated", "adam_advanced"):
                if not any(record.get(key) for record in ranks.values()):
                    self.missing.append(name + ".VALID.inactive." + key)

    def step(self, path, row, dp, *, world=8):
        """Validate consumed batches and version evidence only after successful updates."""
        step = row["step"]
        path += f".step_{step}"
        epoch, samples = expected_batch(step, dp, size=6 * world, world=world)
        self.equal(path + ".DATA", [epoch, samples], [row["epoch"], row["samples"]])
        for key in ("prompt", "prompt_ids", "tokens", "mask", "attention", "rng", "next_rng", "lr", "after_lr",
                    "responses", "valid_tokens", "trajectory_ids"):
            if not row.get(key):
                self.missing.append(path + "." + key)
        self.equal(path + ".owner", True, row["owner"])
        self.equal(path + ".policy", [step - 1, step - 1, step],
                   [row["requested"], row["admitted"], row["published"]])
        if not row["served"] or None in row["served"]:
            self.missing.append(path + ".worker_policy_version")
        else:
            self.equal(path + ".served", [step - 1], sorted(set(row["served"])))

    def pair(self, name, source, resumed, *, world=8):
        """Only F has a same-history continuation for RNG, sample and LR comparison."""
        for rank in range(world):
            path = f"{name}.rank_{rank}"
            try:
                left, right = source[rank], resumed[rank]
                self.equal(path + ".dp", left["dp"], right["dp"])
                self.equal(path + ".S0-S1", left["S0"], right["S1"])
                for key in ("model", "optimizer", "scheduler", "dataloader", "cpu_rng", "device_rng",
                            "progress", "next_rng"):
                    if not left["S0"].get(key):
                        self.missing.append(path + "." + key)
                optimizer = left["S0"]["optimizer"]
                if left.get("fp32") and right.get("fp32"):
                    self.equal(path + ".FP32.layout", left["fp32"], right["fp32"])
                if name == "N":
                    self.controlled_rng(path, left, right)
                if left["fp32"]["native_only"]:
                    if _has_field(optimizer, "fp32_from_fp16_params"):
                        self.errors.append(path + ".FP32.unexpected_export")
                elif left["fp32"]["independent"] and not _has_field(optimizer, "fp32_from_fp16_params"):
                    self.errors.append(path + ".optimizer.fp32_from_fp16_params")
                for field in ("exp_avg", "exp_avg_sq", "step"):
                    if not _has_field(optimizer, field):
                        self.missing.append(path + ".optimizer." + field)
                self.equal(path + ".LR", left["steps"][1]["after_lr"], right["steps"][0]["lr"][0])
                if name == "F":
                    for i in range(2):
                        for key in ("samples", "prompt_ids", "prompt", "lr", "after_lr", "rng", "next_rng"):
                            self.equal(f"{path}.step_{i + 3}.{key}",
                                       left["steps"][i + 2][key], right["steps"][i][key])
            except (KeyError, IndexError, TypeError) as error:
                self.missing.append(f"{path}: {error}")
