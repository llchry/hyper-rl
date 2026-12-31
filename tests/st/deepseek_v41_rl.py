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
"""Launch and verify one complete DeepSeek-V4.1 GRPO scenario per invocation."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import traceback
from uuid import uuid4

import pyarrow.parquet as pq
import yaml

from hyper_rl.config.deepseek_v41 import validate_deepseek_v41_parallel
from .deepseek_v41_ep import ARCH, check_metrics, check_rank_reports, check_traffic, preflight, recipe, save_json
from .st_cases import REPO_ROOT
from . import _v41_router
from .st_evidence import read_json, require
from .st_runtime import execute


@dataclass(frozen=True)
class Scenario:
    """One local rollout server per node and a global training EP mesh."""

    nodes: int
    local: int
    ep: int

    @property
    def world(self) -> int:
        """Return the number of global training processes."""
        return self.nodes * self.local


CASES = {"single": Scenario(1, 1, 1), "eight": Scenario(1, 8, 4), "dual": Scenario(2, 8, 16),
         "deep": Scenario(1, 8, 8)}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inputs(case: Scenario, data: Path, steps: int) -> tuple[Path, Path, dict, str]:
    require(steps >= 2, "Each scenario needs at least two complete steps")
    training = pq.ParquetFile(data / "train.parquet")
    columns = set(training.schema_arrow.names)
    answer = "answer" if "answer" in columns else "ansower"
    require({"question", answer} <= columns, f"Expected question and answer (or ansower), found {sorted(columns)}")
    require(training.metadata.num_rows >= steps * case.world, f"Need at least {steps * case.world} training rows")
    if case.world == 1:
        hf = Path(os.environ["TINY_HF"]).resolve()
        native = Path(os.environ["TINY_VLLM"]).resolve()
        for path in (hf, native):
            config = read_json(path / "config.json")
            text = config.get("text_config", config)
            require(ARCH in config["architectures"] and (text["num_hidden_layers"], text["n_routed_experts"]) == (4, 4),
                    f"Expected V4.1 Tiny 4L4E at {path}")
            require(any(path.glob("*.safetensors")), f"Missing Tiny weights at {path}")
        require(_sha(hf / "tokenizer.json") == _sha(native / "tokenizer.json"), "Tiny tokenizers differ")
        model = read_json(hf / "config.json")
        return hf, native, model.get("text_config", model), answer
    root = Path(os.environ["DS_EP_CROP"]).resolve()
    require(not os.getenv("ENGRAM_ASSETS"), "Unset ENGRAM_ASSETS for compact Flash profiles")
    profile = "4l8e" if case == CASES["deep"] else "3l16e"
    actor = preflight(root, data, case.ep, rollout=True, world=case.world, answer_column=answer, profile=profile)
    return root / "actor", root / "vllm", actor, answer


def make_recipe(case: Scenario, steps: int, data: Path, output: Path, port: int) -> tuple[dict, dict]:
    """Keep both phases on the allocated devices and use two sampled responses per prompt."""
    hf, native, actor, answer = _inputs(case, data, steps)
    cfg = recipe(hf.parent, data, output, case.ep, port, rollout=True, actor_path=hf)
    cfg["data"].update(max_train_samples=case.world * steps, prompt_column="question", answer_column=answer)
    cfg["train"]["max_steps"] = steps
    mesh = cfg["train"]["accelerator"]
    mesh.update(dp_shard=case.world, ep=case.ep, edp_shard=case.world // case.ep)
    vllm = cfg["rollout"]["vllm"]
    vllm.update(model_path=str(native), colocated_nodes=case.nodes, data_parallel_size=case.local,
                tensor_parallel_size=1, enable_expert_parallel=False)
    validate_deepseek_v41_parallel(cfg, hf)
    contract = {"topology": asdict(case), "steps": steps, "answer_column": answer,
                "layers": actor["num_hidden_layers"],
                "experts": actor["n_routed_experts"], "top_k": actor["num_experts_per_tok"],
                "data_sha256": _sha(data / "train.parquet"), "tokenizer_sha256": _sha(hf / "tokenizer.json")}
    for key, path in (("actor", hf), ("rollout", native)):
        index = path / "model.safetensors.index.json"
        if index.is_file():
            contract[key + "_index_sha256"] = _sha(index)
        model = read_json(path / "config.json")
        model.pop("v41_engram_assets_path", None)
        contract[key + "_config_sha256"] = hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()
    if case.world > 1:
        manifest = read_json(hf.parent / "crop.json")
        contract.update(profile=manifest["profile"], weight_bytes=manifest["weight_bytes"])
    return cfg, contract


def verify(output: Path, contract: dict, node: int, *, save: bool = True) -> dict:
    """Combine per-step global evidence and check that every local process exited training."""
    case = Scenario(**contract["topology"])
    steps = contract["steps"]
    actor = {"num_hidden_layers": contract["layers"], "n_routed_experts": contract["experts"]}
    for rank in range(node * case.local, (node + 1) * case.local):
        status = read_json(output / f"rank-{rank}.json")
        require(status == {"rank": rank, "steps": steps, "finished": True}, f"Missing completion on rank {rank}")
    rows = {}
    for step in range(1, steps + 1):
        reports = read_json(output / f"step-{step}.json")["ranks"]
        check_rank_reports(reports, case.ep, actor, rollout=True, completed=step, world=case.world)
        hosts = {report["host"] for report in reports}
        require(len(hosts) == case.nodes, "Unexpected number of hosts")
        check_traffic(reports, cross_host=case.nodes > 1)
        for rank, report in enumerate(reports):
            require(report["sampled_version"] == step - 1 and report["served_version"] == step
                    and report["metrics"]["policy/version"] == step,
                    f"Worker version mismatch on rank {rank}")
            require(report["local_rank"] == rank % case.local, "Inconsistent local rank")
            require(report["metrics"].get("train/optimizer_steps", 0) > 0
                    and report["metrics"].get("train/learning_rate", 0) > 0, f"Missing update on rank {rank}")
            require(report["host"] == reports[rank // case.local * case.local]["host"], "Ranks span wrong nodes")
            if case.nodes > 1:
                require({reports[peer]["host"] for peer in report["group"]} == hosts, "EP group is not cross-node")
        rows[step] = reports[0]["metrics"]
    positive = check_metrics(rows, steps)
    if save:
        save_json(output / "training.json", {"nonzero_gradient": positive, "steps": rows})
    return {"steps": steps, "hosts": sorted(hosts), "policy_version": steps, "ep": case.ep,
            "layers": contract["layers"], "experts": contract["experts"],
            "experts_per_rank": contract["experts"] // case.ep, "nonzero_gradient": positive,
            "cross_node_ep": case.nodes > 1, "training_ep": case.ep > 1}


def summarize(root: Path, name: str, run_id: str, strict: bool) -> dict:
    """Recheck archived results on one machine, including clean exit on both nodes."""
    path = root / name / run_id
    case = CASES[name]
    first = path / "run-node0"
    contract = read_json(first / "contract.json")
    require(contract["run_id"] == run_id and contract["case"] == name
            and contract["topology"] == asdict(case), "Wrong archived run")
    nodes = []
    for node in range(case.nodes):
        output = path / f"run-node{node}"
        info = read_json(output / "result.json")
        require(info["status"] == "PASS" and info["node"] == node and info["run_id"] == run_id,
                f"Incomplete run on node {node}")
        require(read_json(output / "contract.json") == contract, "Different contracts")
        for step in range(1, contract["steps"] + 1):
            file = f"step-{step}.json"
            if node:
                require(read_json(first / file) == read_json(output / file), f"Different reports for step {step}")
        result = verify(output, contract, node, save=False)
        require(not strict or result["nonzero_gradient"], "No positive gradient norm")
        nodes.append(info["host"])
    require(sorted(nodes) == result["hosts"], "Host identity mismatch")
    mode = contract.get("router_mode", "off")
    result.update(_v41_router.verify_evidence(first, mode, case.local, contract["layers"]))
    return {"case": name, "run_id": run_id, "status": "PASS", "revision": contract["revision"], **result}


def _environment(case: Scenario) -> None:
    visible = os.getenv("RL_ST_DEVICES") or os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    visible = visible or ",".join(map(str, range(case.local)))
    ids = [int(part) for part in visible.split(",")]
    require(len(ids) == len(set(ids)) == case.local and min(ids) >= 0, f"Allocate exactly {case.local} local NPUs")
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, ids)), RL_ST_BACKEND="host",
                      VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_HOST_IP="127.0.0.1", VLLM_BATCH_INVARIANT="0",
                      HCCL_IF_BASE_PORT="62000", HCCL_NPU_SOCKET_PORT_RANGE="62000-62099",
                      VLLM_ASCEND_ENABLE_NZ="0", HYPER_RL_VLLM_LEADER_FIRST="1", HCCL_DETERMINISTIC="true",
                      PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    if case.nodes == 1:
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    for key in ("VLLM_PLUGINS", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "WORLD_SIZE", "GROUP_RANK",
                "MASTER_ADDR", "MASTER_PORT", "HYPER_RL_ASYNC_TRAINING", "ENABLE_DEEPSEEK_V4_BRIDGE"):
        os.environ.pop(key, None)
    for key in ("no_proxy", "NO_PROXY"):
        os.environ[key] = os.getenv(key, "") + ",127.0.0.1,localhost,::1"


def _launch(args: argparse.Namespace, cfg: dict, output: Path) -> None:
    # The compatibility module imports torch. Set device visibility before importing it.
    from examples.gsm8k.scripts import deepseek_v41_runtime as runtime

    case = CASES[args.case]
    env = os.environ
    env.update(EP=str(case.ep), EDP_SHARD=str(case.world // case.ep), HF_MODEL=cfg["model"]["weights_path"],
               VLLM_MODEL=cfg["rollout"]["vllm"]["model_path"], TRAIN_DATA=cfg["data"]["train_path"])
    with tempfile.TemporaryDirectory(prefix="v41-") as temporary:
        work = Path(temporary)
        runtime.prepare(work, cfg)
        if args.router_mode != "off":
            _v41_router.stage(work, output, args.router_mode, runtime)
        env["PYTHONPATH"] = os.pathsep.join([str(work), str(REPO_ROOT), env.get("PYTHONPATH", "")])
        cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes", str(case.nodes),
               "--node-rank", str(args.node_rank), "--nproc-per-node", str(case.local),
               "--master-addr", args.master_addr, "--master-port", str(args.master_port),
               "--max-restarts", "0", "--log-dir", str(output / "torchrun"), "--redirects", "3",
               "--module", "tests.st._deepseek_v41_rl_worker", str(work / "launch.yaml"), str(output)]
        save_json(output / "command.json", {"argv": cmd})
        print(f"Starting {case.world} global ranks. Logs in {output}", flush=True)
        execute(cmd, output, 1, output.name, args.timeout, "")


def _run(args: argparse.Namespace, output: Path, info: dict) -> dict:
    case = CASES[args.case]
    require(args.node_rank in range(case.nodes), "Invalid node rank")
    if case.nodes > 1:
        require(args.master_addr not in ("localhost", "127.0.0.1", "::1", "0.0.0.0", ""),
                "Use the routable address of node 0 for --master-addr")
        require(os.getenv("GLOO_SOCKET_IFNAME") != "lo", "Remove loopback-only GLOO_SOCKET_IFNAME for two hosts")
    require(args.master_port != args.port and args.timeout > 0, "Use separate rendezvous and vLLM ports")
    for port in (args.master_port, args.port):
        require(1024 <= port <= 65535 and not (62000 <= port <= 62099 or 62600 <= port <= 62799), "Port conflict")
    _environment(case)
    info["devices"] = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    info["strict_grad"] = args.strict_grad
    cfg, contract = make_recipe(case, args.steps, Path(os.environ["RL_ST_DATA"]).resolve(), output, args.port)
    runtime_mode = os.environ.setdefault("DEEPSEEK_V41_RUNTIME", "compat")
    require(runtime_mode in ("compat", "native"), "Expected compat or native")
    if args.router_mode != "off":
        require(runtime_mode == "native" and args.case == "deep", "Router diagnostics require native TC05")
    info["router_mode"] = contract["router_mode"] = args.router_mode
    contract.update(run_id=args.run_id, case=args.case, runtime=runtime_mode, port=args.port,
                    strict_grad=args.strict_grad,
                    revision=info["revision"], versions=info["versions"])
    save_json(output / "contract.json", contract)
    (output / "recipe.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(json.dumps(contract, indent=2), flush=True)
    if args.check:
        return {"status": "INPUTS_OK", "trained": False}
    try:
        with (output / "npu-smi.log").open("w", encoding="utf-8") as log:
            subprocess.run(["npu-smi", "info"], stdout=log, stderr=subprocess.STDOUT, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"Could not collect npu-smi info: {error}")
    _launch(args, cfg, output)
    result = verify(output, contract, args.node_rank)
    result.update(_v41_router.verify_evidence(output, args.router_mode, case.local, contract["layers"]))
    if not result["nonzero_gradient"]:
        print("No non-zero gradient observed. Inspect reward/zero_std_groups and training.json.")
    require(not args.strict_grad or result["nonzero_gradient"], "No positive gradient norm")
    return {"status": "PASS", "trained": True, **result}


def main() -> None:
    """Keep logs and a terminal result even when validation or a worker fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--router-mode", choices=("off", "observe", "repair"), default="off",
                        help="TC05 only: inspect factory binding or repair a verified stale reference")
    parser.add_argument("--steps", type=int, default=3, help="GRPO steps (minimum 2, default %(default)s)")
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=29591)
    parser.add_argument("--port", type=int, default=18501)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--run-id")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Inspect the inputs without starting training")
    mode.add_argument("--summary", action="store_true", help="Recheck completed node outputs under one run ID")
    parser.add_argument("--strict-grad", action="store_true")
    args = parser.parse_args()
    if not args.run_id and (args.case == "dual" or args.summary):
        parser.error("Specify --run-id, using the same ID on both nodes")
    args.run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,90}", args.run_id):
        parser.error("Invalid run identifier")
    root = Path(os.getenv("RL_ST_RESULT_ROOT", REPO_ROOT / "output/deepseek-v41-rl")).resolve()
    if args.summary:
        summary = summarize(root, args.case, args.run_id, args.strict_grad)
        save_json(root / args.case / args.run_id / "summary.json", summary)
        print(json.dumps(summary, indent=2))
        return
    mode = "check" if args.check else "run"
    output = root / args.case / args.run_id / f"{mode}-node{args.node_rank}"
    output.mkdir(parents=True, exist_ok=False)
    print(f"DS_RL_RESULT {output}", flush=True)
    info = {"case": args.case, "node": args.node_rank, "host": socket.gethostname(), "run_id": args.run_id,
            "started_utc": datetime.now(timezone.utc).isoformat(), "status": "RUNNING"}
    save_json(output / "result.json", info)
    try:
        info["revision"] = "unknown"
        try:
            git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                 check=False, cwd=REPO_ROOT)
            info["revision"] = git.stdout.strip() or "unknown"
        except FileNotFoundError:
            pass
        versions = {}
        for name in ("torch", "torch-npu", "hyper-parallel", "transformers", "vllm", "vllm-ascend"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = "unavailable"
        info["versions"] = versions
        info.update(_run(args, output, info))
    except BaseException as error:
        info.update(status="FAIL", error=str(error))
        (output / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        info["ended_utc"] = datetime.now(timezone.utc).isoformat()
        save_json(output / "result.json", info)
        print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
