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
"""Coordinate checkpoint save, restart and failure tests across two A3 hosts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

from hyper_rl.trainer.checkpoint_integrity import CHECKPOINT_SCHEMA
from tests.st._transaction_probe import write_event
from tests.st._transaction_supervisor import isolate, supervise
from tests.st.resume_checks import Checks, expected_batch

ROOT = Path(__file__).resolve().parents[2]


def _boot_id():
    return hashlib.sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _wait(path, failure, timeout):
    deadline = time.monotonic() + timeout
    while not path.is_file():
        if failure.exists():
            raise RuntimeError(f"Peer failed: {failure}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Waiting for {path}. Check shared storage and both node logs.")
        time.sleep(0.5)
    return _read(path)


def _validate_pair(left, right):
    if left["boot"] == right["boot"]:
        raise ValueError("Both ranks are on the same host")
    if left["settings"] != right["settings"]:
        raise ValueError("Different commits, storage roots, endpoints or timeouts")


def _check(root):
    checks = Checks()
    directory = root / "save/checkpoints/step_2"
    marker = _read(directory / "checkpoint_complete.json")
    checks.equal("commit", [CHECKPOINT_SCHEMA, 2, 16, 16],
                 [marker["schema"], marker["step"], marker["world_size"], len(marker["shards"])])
    weights = set()
    for rank in range(16):
        label = f"rank_{rank}"
        shard = marker["shards"][rank]
        checks.equal(label + ".owner", [rank, rank, 16],
                     [shard["rank"], shard["sampler"]["dp_rank"], shard["sampler"]["dp_size"]])
        checks.equal(label + ".runtime", True, (directory / label).is_dir())
        source, restored = [_read(root / phase / f"{label}.json") for phase in ("save", "restore")]
        for phase, rec in (("save", source), ("restore", restored)):
            checks.equal(label + "." + phase, [rank, rank // 8, rank % 8, phase],
                         [rec["rank"], rec["node"], rec["local"], rec["phase"]])
        checks.equal(label + ".fresh", True, source["process"] != restored["process"])
        checks.equal(label + ".versions", source["versions"], restored["versions"])
        start = source["boundary"]
        weights.add(start["model"]["sha256"])
        for field in ("model", "optimizer", "scheduler", "loader", "progress", "rng", "lr"):
            if not start.get(field):
                checks.missing.append(f"{label}.boundary.{field}")
        for domain in ("cpu", "npu"):
            checks.equal(f"{label}.{domain}.stimulus", True,
                         restored["initial_rng"][domain] != start["rng"][domain])
        checks.equal(label + ".weight_stimulus", True, restored["initial_model"] != start["model"])
        checks.equal(label + ".boundary", start, restored["boundary"])
        checks.equal(label + ".next", source["next"], restored["next"])
        checks.equal(label + ".final", source["final"], restored["final"])
        for key, step in (("boundary", 2), ("final", 3)):
            item = restored[key]
            checks.equal(label + "." + key + ".step", [step, step, True],
                         [item["progress"]["global_step"], item["adam_step"], item["active"]])
        for field in ("lr", "model", "optimizer"):
            checks.equal(label + ".changed." + field, True, start[field] != restored["final"][field])
        trajectory = source["prefix"] + [restored["next"]]
        checks.equal(label + ".steps", 3, len(trajectory))
        for step, row in enumerate(trajectory, 1):
            batches = [expected_batch(step, i, size=96, world=16)[1] for i in range(16)]
            checks.equal(f"{label}.step{step}", [batches[rank], sum(map(sum, batches))],
                         [row["samples"], row["total"]])
    checks.equal("distinct weight shards", 16, len(weights))
    return checks


PHASES = {
    1: ("save", "restore"),
    2: ("C", "D"),
    3: ("C", "D"),
    4: ("save", "crash", "restore"),
    5: ("save", "middle", "restore"),
    6: ("save", "reject"),
}


def _verify_case(root, case):
    if case in (2, 3):
        from tests.st._two_node_grpo import check
        return check(root, 8 if case == 3 else 1)
    if case == 6:
        checks = Checks()
        source = root / "save/checkpoints/step_2"
        marker = _read(source / "checkpoint_complete.json")
        checks.equal("source", [16, 2, CHECKPOINT_SCHEMA, 16],
                     [marker["world_size"], marker["step"], marker["schema"], len(marker["shards"])])
        for rank in range(8):
            rec = _read(root / f"reject/rank_{rank}.json")
            checks.equal(f"reject.{rank}", [rank, str(source), "Checkpoint world size does not match the active job: "
                                          "checkpoint=16, active=8"], [rec["rank"], rec["path"], rec["reason"]])
        return checks
    checks = _check(root)
    if case == 4:
        hit = _read(root / "crash/hit.json")
        checks.equal("fault", [8, 3], [hit["rank"], hit["step"]])
        fault = _read(root / "node1/crash.json")
        checks.equal("killed", [-9, True, True], [fault["exit"], fault["injected"],
                                                  hit["pid"] in fault["killed_children"]])
        partial = root / "crash/checkpoints/step_3"
        checks.equal("completion", False, (partial / "checkpoint_complete.json").exists())
        for rank in range(16):
            checks.equal(f"partial.{rank}", rank != 8, (partial / f"rank_{rank}").is_dir())
            rec = _read(root / f"restore/reject_{rank}.json")
            checks.equal(f"reject.{rank}", [rank, str(partial),
                         f"Checkpoint completion manifest is missing: {partial}/checkpoint_complete.json"],
                         [rec["rank"], rec["path"], rec["reason"]])
    if case == 5:
        for rank in range(16):
            source, middle, final = [_read(root / job / f"rank_{rank}.json") for job in PHASES[5]]
            checks.equal(f"process.{rank}", 3, len({x["process"] for x in (source, middle, final)}))
            checks.equal(f"first.{rank}", source["first"], middle["first"])
            checks.equal(f"second.{rank}", source["prefix"][1], middle["second"])
            for field in ("boundary", "next", "final"):
                checks.equal(f"middle.{rank}.{field}", source[field], middle[field])
    return checks


def _phase(args, case, root, mine, peer, index, phase):
    node = args.node_rank
    (root / phase).mkdir(exist_ok=True)
    port = args.port + index
    single = phase == "reject"
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nnodes={1 if single else 2}", "--nproc-per-node=8",
           f"--node-rank={node}", f"--master-addr={args.master_addr}", f"--master-port={port}", "--max-restarts=0"]
    if case in (2, 3):
        cmd = [sys.executable, "-m", "tests.st._two_node_grpo", str(root), phase, str(node),
               "8" if case == 3 else "1", args.master_addr, *cmd]
    else:
        cmd.extend(["--module", "tests.st._two_node_worker", str(root), phase, str(node)])
    details = dict(port=port)
    print(f"MN-{case:03d} {phase} {mine / (phase + '.log')}", flush=True)
    options = dict(peer_failure=peer / "failed.json")
    if phase == "crash":
        options["hit"] = root / "crash/hit.json" if node == 1 else peer / "crash.json"
    if single and node == 1:
        details["waiting_only"] = True
    else:
        supervise(cmd, ROOT, mine / f"{phase}.log", args.timeout, details, **options)
    write_event(mine / f"{phase}.json", details)
    _wait(peer / f"{phase}.json", peer / "failed.json", args.timeout + 60)


def _coordinate(args, root, mine, peer):
    failure = peer / "failed.json"
    settings = dict(root=str(root), master=args.master_addr, port=args.port, timeout=args.timeout,
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                   timeout=10, text=True).strip())
    case = getattr(args, "case", 1)
    label = f"MN-{case:03d}"
    settings["case"] = label
    if case in (2, 3):
        from tests.st._two_node_grpo import assets
        settings["assets"] = assets()
    info = dict(settings=settings, boot=_boot_id(), nonce=uuid.uuid4().hex)
    write_event(mine / "ready.json", info)
    other = _wait(peer / "ready.json", failure, args.timeout)
    _validate_pair(info, other)
    write_event(mine / "ack.json", other["nonce"])
    if _wait(peer / "ack.json", failure, args.timeout) != info["nonce"]:
        raise RuntimeError("Stale run directory. Use a fresh --run-id on both nodes")
    for index, phase in enumerate(PHASES[case]):
        _phase(args, case, root, mine, peer, index, phase)
    if args.node_rank == 0:
        checks = _verify_case(root, case)
        result = dict(case=label, status=checks.status, checks=checks.count, errors=checks.errors,
                      missing=checks.missing, settings=settings)
        lines = [f"# {label} {checks.status}", "", settings["commit"], "", f"Checks {checks.count}",
                 "", "Phases " + " / ".join(PHASES[case]), "", *checks.errors, *checks.missing]
        (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        write_event(root / "result.json", result)
    result = _wait(root / "result.json", failure, args.timeout)
    print(result["status"], root / "result.json", flush=True)
    if result["status"] != "PASS":
        raise AssertionError(f"{label} state or continuation checks failed")


def _interrupt(signum, frame):
    raise InterruptedError(f"Signal {signum}")


def main():
    """Start once on each host with different node ranks and the same fresh run ID."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=sorted(PHASES), default=1)
    parser.add_argument("--node-rank", type=int, required=True, choices=(0, 1))
    parser.add_argument("--master-addr", required=True)
    parser.add_argument("--port", type=int, default=29751)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if not args.root.is_absolute() or not re.fullmatch("[A-Za-z0-9_-]{1,64}", args.run_id):
        parser.error("Use an absolute shared root and an alphanumeric run ID")
    if not 1024 <= args.port <= 65536 - len(PHASES[args.case]) or args.timeout <= 0:
        parser.error("Require a consecutive port per phase and a positive timeout")
    os.environ["MN_CASE"] = str(args.case)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), os.getenv("PYTHONPATH")]))
    isolate()
    signal.signal(signal.SIGTERM, _interrupt)
    os.environ.setdefault("HYPER_PARALLEL_PLATFORM", "torch")
    os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    root = args.root.resolve() / f"mn-{args.case:03d}-{args.run_id}"
    mine = root / f"node{args.node_rank}"
    peer = root / f"node{1 - args.node_rank}"
    mine.mkdir(parents=True, exist_ok=False)
    try:
        _coordinate(args, root, mine, peer)
    except BaseException as exc:
        error = dict(reason=str(exc), error=type(exc).__name__)
        write_event(mine / "failed.json", error)
        if args.node_rank == 0 and not (root / "result.json").exists():
            status = "INCONCLUSIVE" if isinstance(exc, (FileNotFoundError, KeyError)) else "FAIL"
            write_event(root / "result.json", dict(case=f"MN-{args.case:03d}", status=status, **error))
        raise


if __name__ == "__main__":
    main()
