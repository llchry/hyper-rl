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
"""Container-side adapter to the repository's standard distributed ST launcher."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def _prepare_v41(config: Path) -> Path:
    """Stage model views and compatibility imports before any distributed worker starts."""
    work = config.parent / f"{config.stem}-runtime"
    work.mkdir(mode=0o700)
    # The phase YAML is authoritative, even if launched from an existing GSM8K shell.
    for key in ("HF_MODEL", "VLLM_MODEL", "TRAIN_DATA", "ENABLE_DEEPSEEK_V4_BRIDGE",
                "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR"):
        os.environ.pop(key, None)
    script = Path(__file__).resolve().parents[2] / "examples/gsm8k/scripts/deepseek_v41_runtime.py"
    subprocess.run([sys.executable, str(script), str(work), str(config)], check=True)
    os.environ["PYTHONPATH"] = os.pathsep.join([str(work), os.environ["PYTHONPATH"]])
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(config.parent / "torch_extensions"))
    prepared = config.with_suffix(".prepared.yaml")
    shutil.copyfile(work / "launch.yaml", prepared)
    return prepared


def main() -> None:
    """Launch fresh Trainer ranks and expose their logs to the host validator."""
    # The port allocator requires Linux fcntl. Keep phase preparation testable on other hosts.
    from tests.common.distributed_launcher import torchrun_case  # pylint: disable=import-outside-toplevel
    config = Path(sys.argv[1]).resolve()
    if os.getenv("RL_ST_RESUME_JOB") and os.getenv("RL_ST_V41_PREPARE") == "1":
        config = _prepare_v41(config)
    os.environ["RL_ST_CONFIG"] = str(config)
    original_cwd = Path.cwd()
    # The result mount preserves rank evidence if SIGKILL prevents the final log drain.
    with tempfile.TemporaryDirectory(prefix=f"hyper_rl-st-{config.stem}-", dir=config.parent) as directory:
        phase = Path(directory)
        os.chdir(phase)
        try:
            torchrun_case(str(Path(__file__).with_name("_worker.py")), "test_train",
                          num_proc=int(sys.argv[2]), master_port=int(os.environ["RL_ST_MASTER_PORT"]))
        finally:
            for log in sorted(phase.rglob("*.log")):
                print(f"Worker log: {log}")
                # Once drained, the phase log is the persistent record.
                with log.open(errors="replace") as stream:
                    for line in stream:
                        print(line, end="")
            os.chdir(original_cwd)


if __name__ == "__main__":
    main()
