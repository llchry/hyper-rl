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
"""MN-002/003: real 4L8E GRPO via the repository's multi-node runtime and loopback relay."""
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from hyper_rl.trainer.checkpoint_integrity import CHECKPOINT_SCHEMA, file_digest
from tests.st.resume_checks import Checks, digest


def assets():
    """Compare input metadata before either host starts a training process."""
    from tests.st.checkpoint_resume import _flash_assets

    for name in ("RL_ST_MODEL", "VLLM_MODEL", "RL_ST_DATA"):
        if not Path(os.environ[name]).is_absolute():
            raise ValueError(f"Use an absolute {name}")
    os.environ["RL_ST_V41_MODE"] = "validation_crop"
    report = {}
    _flash_assets(Path(os.environ["RL_ST_MODEL"]), report)
    model = report["v41"]
    if (model["layers"], model["experts"]) != (4, 8):
        raise ValueError("MN-002/003 require the 4L8E validation crop")
    data = Path(os.environ["RL_ST_DATA"])
    return dict(hf=model["hf_config"], rollout=model["rollout_config"], runtime=model["runtime"],
                data=[file_digest(data / f"{split}.parquet") for split in ("train", "test")])


def _expand(cfg, ep):
    """The per-host template has already validated the 8 local rollout devices."""
    mesh = cfg["train"]["accelerator"]
    if (mesh["tp"], mesh.get("cp", 1), mesh["dp_shard"], mesh["ep"]) != (1, 1, 8, ep):
        raise ValueError("Unexpected local training mesh")
    mesh.update(dp_shard=16, edp_shard=2 if ep == 8 else 1)
    cfg["data"]["max_train_samples"] = 96
    cfg["rollout"]["vllm"]["max_num_seqs"] = 32


def _launch(root, job, node, ep, master, command):
    from tests.st._launch import _prepare_v41
    from tests.st.checkpoint_resume import prepare_job

    work = root / f"node{node}"
    phase = root / job
    cfg = prepare_job(job, 18500, Path(os.environ["RL_ST_MODEL"]), Path(os.environ["RL_ST_DATA"]),
                      root, Path(os.environ["VLLM_MODEL"]))
    template = work / f"{job}.yaml"
    template.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    os.environ.update(EP=str(ep), EDP_SHARD="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HX_MULTINODE="1", HX_BARRIER_DIR=str(root / "barriers"), HX_BARRIER_TOKEN=job,
                      HYPER_RL_FAILURE_DIR=str(phase), VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      VLLM_HOST_IP="127.0.0.1", VLLM_SERVER_DEV_MODE="1", VLLM_ASCEND_ENABLE_NZ="0",
                      TASK_QUEUE_ENABLE="2", TOKENIZERS_PARALLELISM="false", VLLM_BATCH_INVARIANT="0",
                      HCCL_IF_BASE_PORT="64600", HCCL_HOST_SOCKET_PORT_RANGE="60000-61999",
                      HCCL_NPU_SOCKET_PORT_RANGE="64600-64799", HCCL_DETERMINISTIC="true")
    for key in ("VLLM_PLUGINS", "HX_SKIP_FINAL_PUBLISH", "HX_FREEZE_PATTERNS"):
        os.environ.pop(key, None)
    prepared = _prepare_v41(template)
    cfg = yaml.safe_load(prepared.read_text(encoding="utf-8"))
    _expand(cfg, ep)
    os.environ["EDP_SHARD"] = str(cfg["train"]["accelerator"]["edp_shard"])
    prepared.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    local, remote = "127.0.0.1:18500", f"{master}:18501"
    listen, target = (remote, local) if node == 0 else (local, remote)
    with subprocess.Popen([sys.executable, "-m", "hyper_rl.launcher.tcp_proxy",
                           "--listen", listen, "--target", target]) as relay:
        try:
            try:
                code = relay.wait(timeout=1)
            except subprocess.TimeoutExpired:
                subprocess.run([*command, "--module", "tests.st._two_node_grpo", "worker",
                                str(prepared), str(phase)], check=True)
                if relay.poll() is not None:
                    raise RuntimeError("Rollout relay exited during training")
            else:
                raise RuntimeError(f"Rollout relay failed to start: {code}")
        finally:
            relay.terminate()
            try:
                relay.wait(timeout=5)
            except subprocess.TimeoutExpired:
                relay.kill()


def _worker(prepared, phase):
    from hyper_rl.launcher.multinode_patch import install
    install()
    from hyper_rl.cli import main
    from tests.st._resume_probe import observe

    sys.argv = ["train_rl.py", prepared]
    observe(Path(phase).name, phase, main, world=16)


def check(root, ep):
    """Use the C/D normal restart gates on all sixteen logical DP positions."""
    checks = Checks()
    jobs = {}
    for job, step in (("C", 2), ("D", 4)):
        directory = root / job
        ranks = {i: json.loads((directory / f"rank_{i}.json").read_text()) for i in range(16)}
        checks.job(job, ranks, world=16)
        jobs[job] = ranks
        mesh = [rec["expert_mesh"] for rec in ranks.values()]
        checks.equal(job + ".ep_size", [ep] * 16, [info[0] for info in mesh])
        if ep == 8:
            checks.equal(job + ".ep_ranks", sorted(list(range(8)) * 2), sorted(info[1] for info in mesh))
            checks.equal(job + ".edp", [2] * 16, [info[2] for info in mesh])
            for rank, rec in ranks.items():
                model = rec["S0" if job == "C" else "S2"]["model"]
                if not any(".experts." in key for key in model):
                    checks.missing.append(f"{job}.rank_{rank}.expert_weights")
        path = directory / "checkpoints" / f"step_{step}"
        marker = json.loads((path / "checkpoint_complete.json").read_text())
        topo = marker["optimizer_parallel_topology"]
        checks.equal(job + ".mesh", [CHECKPOINT_SCHEMA, step, 16, 16, 16, ep, 2 if ep == 8 else 1],
                     [marker["schema"], marker["step"], marker["world_size"], len(marker["shards"]),
                      topo["dp_shard"], topo["ep"], topo["edp_shard"]])
        configs = []
        for node in (0, 1):
            config = yaml.safe_load((root / f"node{node}/{job}.prepared.yaml").read_text())
            configs.append(digest(config["train"]))
        checks.equal(job + ".train_config", *configs)
    checks.equal("C-D.expert_mesh", [rec["expert_mesh"] for rec in jobs["C"].values()],
                 [rec["expert_mesh"] for rec in jobs["D"].values()])
    checks.pair("N", jobs["C"], jobs["D"], world=16)
    return checks


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        _worker(*sys.argv[2:])
    else:
        _launch(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6:])
