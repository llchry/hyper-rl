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
"""Run isolated system tests through the current production scripts/train_rl.py entry point."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid

import pytest
import yaml

from .st_cases import GRPO_MOE, REPO_ROOT, Case, prepare_config
from .st_evidence import validate_phase, validate_sessions

HERE = Path(__file__).resolve().parent
ROOT = REPO_ROOT
BASE_IMAGE = "swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/hyper-rl:v0.23.0.post1-code-agent-arm64"
DEFAULT_RESULT_ROOT = ROOT / "output"


def host_runner() -> bool:
    """Select the interpreter running pytest when the host backend is requested."""
    backend = os.environ.get("RL_ST_BACKEND", "docker")
    if backend not in ("host", "docker"):
        raise ValueError("RL_ST_BACKEND must be host or docker")
    return backend == "host"


def available_port() -> int:
    """Obtain an unused host port; cases run serially to limit allocation races."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def command(case: Case, model: Path, data: Path, output: Path, image: str,
            devices: list[int], phase: int, name: str, master_port: int | None = None,
            resume_job: str | None = None, rollout_model: Path | None = None) -> list[str]:
    """Use a fresh container for each phase, including checkpoint resume."""
    env = {
        "ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, devices[:case.world])),
        "HYPER_PARALLEL_PLATFORM": "torch",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HYPER_RESULT_UID": str(os.getuid()),
        "HYPER_RESULT_GID": str(os.getgid()),
        "PYTEST_ADDOPTS": "-o log_cli=true -o log_cli_level=INFO -p no:cacheprovider",
        "PYTHONPATH": "/repo/.:/repo",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_HOST_IP": "127.0.0.1",
        "GLOO_SOCKET_IFNAME": "lo",
        "HYPER_RL_WEIGHT_ORACLE_RUN_ID": output.name,
        "HYPER_RL_WEIGHT_MANIFEST_DIR": "/results/manifests",
        "HYPER_RL_ROLLOUT_ARTIFACT_DIR": "/results/rollouts",
        "HYPER_RL_ROLLOUT_ARTIFACT_STRATEGY": case.strategy,
    }
    env["RL_ST_RESUME_JOB"] = resume_job or ""
    env["RL_ST_V41_PREPARE"] = "1" if rollout_model is not None else ""
    assets = None
    if rollout_model is not None:
        env.update(EP="1", EDP_SHARD="1", VLLM_ASCEND_ENABLE_NZ="0",
                   VLLM_BATCH_INVARIANT="0", TASK_QUEUE_ENABLE="2", HCCL_DETERMINISTIC="true",
                   HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                   VLLM_NO_USAGE_STATS="1", HYPER_RL_VLLM_LEADER_FIRST="1")
        for key in ("DEEPSEEK_V41_RUNTIME", "DEEPSEEK_V41_HCPRE"):
            if os.environ.get(key):
                env[key] = os.environ[key]
        if os.environ.get("ENGRAM_ASSETS"):
            assets = Path(os.environ["ENGRAM_ASSETS"]).resolve(strict=True)
            env["ENGRAM_ASSETS"] = str(assets) if host_runner() else "/engram_assets.json"
    hccl_port = int(os.environ.get("RL_ST_HCCL_BASE_PORT", "62000"))
    if not 1024 <= hccl_port <= 65436:
        raise ValueError("RL_ST_HCCL_BASE_PORT must leave room for a 100-port range")
    env.update(HCCL_IF_BASE_PORT=str(hccl_port),
               HCCL_NPU_SOCKET_PORT_RANGE=f"{hccl_port}-{hccl_port + 99}")
    env["RL_ST_MASTER_PORT"] = str(master_port if master_port is not None else hccl_port - 1)
    if host_runner():
        env.update(PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), os.getenv("PYTHONPATH")))),
                   PATH=os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"])),
                   HYPER_RL_WEIGHT_MANIFEST_DIR=str(output / "manifests"),
                   HYPER_RL_ROLLOUT_ARTIFACT_DIR=str(output / "rollouts"))
        return ["env", "-u", "VLLM_PLUGINS", *(f"{key}={value}" for key, value in env.items()),
                sys.executable, str(HERE / "_launch.py"), str(output / f"phase-{phase}.yaml"), str(case.world)]
    args = ["docker", "run", "--rm", "--name", name, "--privileged",
            "--network=host", "--shm-size=64g"]
    for key, value in env.items():
        args += ["-e", f"{key}={value}"]
    mounts = [(ROOT, "/repo", True),
              (model, "/model", True), (data, "/data", True),
              (output, "/results", False)]
    if rollout_model is not None:
        mounts.append((rollout_model, "/rollout-model", True))
    if assets:
        mounts.append((assets, "/engram_assets.json", True))
    for path in ("/usr/local/dcmi", "/usr/local/Ascend/driver", "/etc/ascend_install.info"):
        mounts.append((Path(path), path, True))
    for host, container, readonly in mounts:
        args += ["-v", f"{host}:{container}" + (":ro" if readonly else "")]
    launch = ["python", "/repo/tests/st/_launch.py",
              f"/results/phase-{phase}.yaml", str(case.world)]
    return args + ["-w", "/repo", image, "/bin/bash", "-lc",
                   "set -e; "
                   "unset VLLM_PLUGINS; "
                   "bash /repo/docker/install_runtime.sh; "
                   "exec " + shlex.join(launch)]


def _validate_devices(case: Case, missing) -> list[int]:
    """Parse and validate allocated physical NPU indices."""
    devices = [int(value) for value in os.environ["RL_ST_DEVICES"].split(",")]
    if len(set(devices)) != len(devices) or any(value < 0 for value in devices):
        pytest.fail("RL_ST_DEVICES must contain unique non-negative physical IDs")
    if len(devices) < case.cards:
        missing(f"{case.name} needs {case.cards} devices")
    if case == GRPO_MOE and len(devices) != case.cards:
        pytest.fail(f"Allocate exactly {case.cards} physical NPUs")
    return devices[:case.cards]


def _require_docker_image(case: Case, missing) -> str:
    """Validate Docker runtime, Ascend driver mounts, and local image availability."""
    image = os.environ.get(f"RL_ST_{case.runner.upper()}_IMAGE", BASE_IMAGE)
    if not shutil.which("docker"):
        missing("Docker is required")
    for driver in ("/usr/local/dcmi", "/usr/local/Ascend/driver", "/etc/ascend_install.info"):
        if not Path(driver).exists():
            missing(f"Missing Ascend driver mount: {driver}")
    probe = subprocess.run(["docker", "image", "inspect", image],
                           capture_output=True, timeout=20, check=False)
    if probe.returncode:
        missing(f"Local image unavailable: {image}; {probe.stderr.decode(errors='replace')}")
    return image


def resources(case: Case) -> tuple[Path, Path, str, list[int]]:
    """Require explicitly selected assets; required CI never passes by skipping."""
    def missing(reason: str) -> None:
        """Expose unavailable resources as a skip locally or a failure in CI."""
        if os.environ.get("RL_ST_REQUIRED", "0") == "1":
            pytest.fail(reason)
        pytest.skip(reason)

    model_key = "RL_ST_MODEL"
    if case.family == "deepseek_v41" and not os.getenv(model_key) and os.getenv("HF_MODEL"):
        model_key = "HF_MODEL"
    for key in (model_key, "RL_ST_DATA", "RL_ST_DEVICES"):
        if not os.environ.get(key):
            missing(f"Set {key} to run {case.name}")
    model, data = Path(os.environ[model_key]).resolve(), Path(os.environ["RL_ST_DATA"]).resolve()
    for path in (model / "config.json", data / "train.parquet", data / "test.parquet"):
        if not path.is_file():
            missing(f"Required asset missing: {path}")
    identity = json.loads((model / "config.json").read_text())
    if case.family == "deepseek_v41":
        if (identity.get("model_type") not in ("deepseek_v4", "deepseek_v41")
                or "DeepseekV41ForCausalLM" not in identity.get("architectures", [])):
            pytest.fail("Expected a DeepseekV41ForCausalLM training export for RL_ST_MODEL")
    elif identity.get("model_type") != case.family:
        pytest.fail(f"{model_key} has model_type={identity.get('model_type')}, expected {case.family}")
    if case == GRPO_MOE and (identity.get("num_hidden_layers"), identity.get("num_experts")) != (48, 128):
        pytest.fail("Expected the full 48-layer, 128-expert Qwen3-30B-A3B checkpoint")
    devices = _validate_devices(case, missing)
    if host_runner():
        return model, data, "", devices
    return model, data, _require_docker_image(case, missing), devices


def _restore_output_owner(output: Path, image: str) -> None:
    """Restore host ownership even when the training container was force-killed."""
    ownership_command = [
        "docker", "run", "--rm", "--user", "0:0", "-v", f"{output.resolve()}:/results",
        "--entrypoint", "chown", image, "-R", f"{os.getuid()}:{os.getgid()}", "/results",
    ]
    result = subprocess.run(ownership_command, capture_output=True, timeout=120, check=False)
    if result.returncode:
        raise RuntimeError(f"Could not restore ownership of {output}: {result.stderr.decode(errors='replace')}")


def execute(args: list[str], output: Path, phase: int, name: str, timeout: int, image: str) -> None:
    """Bound a child process and clean up only its uniquely named ST container."""
    with (output / f"phase-{phase}.log").open("w") as log, subprocess.Popen(
        args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=ROOT
    ) as process:
        try:
            status = process.wait(timeout=timeout)
            if status:
                raise AssertionError(f"Training exited {status}; see {log.name}")
        finally:
            # Docker removes the container on success; this also handles timeout.
            if not host_runner():
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30, check=False)
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            if host_runner():
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                _check_container_cleanup(name, output, image)


def _check_container_cleanup(name: str, output: Path, image: str) -> None:
    remaining = subprocess.run(["docker", "ps", "-aq", "--filter", f"name=^{name}$"],
                                       capture_output=True, timeout=20, check=True)
    if remaining.stdout.strip():
        raise AssertionError(f"ST container cleanup incomplete: {name}")
    _restore_output_owner(output, image)


def run_case(case: Case) -> Path:
    """Run real training and record a verdict only after checking its evidence."""
    model, data, image, devices = resources(case)
    timeout = int(os.environ.get("RL_ST_TIMEOUT", "1800"))
    if timeout <= 0:
        raise ValueError("RL_ST_TIMEOUT must be positive")
    output = Path(os.environ.get("RL_ST_RESULT_ROOT", str(DEFAULT_RESULT_ROOT))).resolve() / (
        f"{case.name}-{uuid.uuid4().hex[:10]}"
    )
    output.mkdir(parents=True)
    report = {"case": asdict(case), "status": "running", "devices": devices,
              "image": image, "model": str(model), "data": str(data), "phases": []}
    started = time.monotonic()
    try:
        for phase in range(1, 3 if case.resume else 2):
            ports = []
            while len(ports) < 3:
                port = available_port()
                if port not in ports:
                    ports.append(port)
            paths = {"model": model, "data": data, "results": output} if host_runner() else {}
            config = prepare_config(case, phase, (ports[0], ports[1]), devices, **paths)
            (output / f"phase-{phase}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
            name = f"hyper_rl-st-{uuid.uuid4().hex[:12]}"
            args = command(case, model, data, output, image, devices, phase, name, master_port=ports[2])
            report["phases"].append({"command": args, "ports": ports})
            (output / "result.json").write_text(json.dumps(report, indent=2))
            execute(args, output, phase, name, timeout, image)
            validate_phase(output, case, phase)
            for port in ports:
                with socket.socket() as listener:
                    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    listener.bind(("127.0.0.1", port))
        if case.runner != "internal":
            validate_sessions(output / "sessions", (0, 1))
        report["status"] = "passed"
    except BaseException as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        (output / "result.json").write_text(json.dumps(report, indent=2))
    return output
