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
"""Explicit one-host and two-host DeepSeek-V4.1 GRPO system tests."""

import os
from pathlib import Path
import subprocess

import pytest

from tests.common.mark_utils import arg_mark
from .st_cases import REPO_ROOT


def _run(case: str) -> None:
    """Use the same isolated command and evidence checks as the operator runbook."""
    if os.getenv("DS_RL_CASE") != case:
        pytest.skip(f"Set DS_RL_CASE={case} and supply the model and data paths")
    script = Path(REPO_ROOT) / "scripts" / "run_deepseek_v41_rl.sh"
    cmd = ["bash", str(script), case]
    if "DS_RL_STEPS" in os.environ:
        cmd.extend(["--steps", os.environ["DS_RL_STEPS"]])
    if case == "dual":
        cmd.extend(["--node-rank", os.environ["DS_RL_NODE_RANK"], "--master-addr", os.environ["DS_RL_MASTER_ADDR"],
                    "--run-id", os.environ["DS_RL_RUN_ID"]])
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level2", card_mark="onecard", essential_mark="essential")
def test_tiny_single_grpo():
    """Run the single-device EP1 baseline."""
    _run("single")


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level2", card_mark="allcards", essential_mark="essential")
def test_flash_eight_grpo():
    """Run EP4 and EDP2 on one eight-device host."""
    _run("eight")


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level2", card_mark="allcards", essential_mark="essential")
def test_flash_dual_grpo():
    """Run one global EP16 trainer and two local generation servers."""
    _run("dual")


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level2", card_mark="allcards", essential_mark="essential")
def test_flash_four_layer_grpo():
    """TC05 exercises four successive MoE layers with one expert per rank."""
    _run("deep")
