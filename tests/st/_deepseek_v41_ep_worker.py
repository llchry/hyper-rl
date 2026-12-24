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
"""Torchrun worker using the real Hyper-RL Actor, trainer and rollout service."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import torch

from hyper_rl.config.loader import load_config
from hyper_rl.trainer.build import build_trainer
from hyper_rl.trainer.distributed import run_synchronized
from .deepseek_v41_ep import CASE, require, save_json
from ._v41_collectives import attach_monitor, monitor_handles, prompt_inputs


def _forward(trainer: Any, report: dict) -> None:
    trainer.residency.move(offload=False)
    trainer.actor.actor_model.eval()
    ids, mask, digest = prompt_inputs(trainer)
    with torch.no_grad():
        values = trainer.actor.sequence_log_probs(ids.to(trainer.device), mask.to(trainer.device))
    report.update(input_sha256=digest, tokens=ids.shape[1], log_probs=values[0].float().cpu().tolist())


def main() -> None:
    """Use the trainer lifecycle exactly once, including exceptional exits."""
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--rollout", action="store_true")
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    logging.getLogger("hyper_rl.utils.monitoring").setLevel(logging.INFO)
    config = load_config(str(args.config), [])
    ep = config["train"]["accelerator"]["ep"]
    trainer = build_trainer(config)
    with monitor_handles() as handles:
        try:
            report = run_synchronized(
                "inspect EP", lambda: attach_monitor(trainer, ep, handles, CASE.world, probe=args.parity)
            )
            if args.parity:
                from ._v41_parity import parity

                run_synchronized("EP parity", lambda: parity(trainer, report, args.config.parent))
            elif not args.rollout:
                run_synchronized("EP forward", lambda: _forward(trainer, report))
        except BaseException as error:
            trainer.lifecycle.fail(error, "deepseek_v41_ep")
            raise
        if args.rollout:
            trainer.train()
            report["steps"] = trainer.state.global_step
        else:
            trainer.lifecycle.close()
        save_json(args.config.parent / f"rank{report['rank']}.json", report)
        print(f"DS_EP_DONE rank={report['rank']} layers={report['layers']}", flush=True)


if __name__ == "__main__":
    main()
