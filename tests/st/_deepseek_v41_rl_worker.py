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
"""Record real GRPO generation, expert routing and publication for each step."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import socket

import torch.distributed as dist

from hyper_rl.config.loader import load_config
from hyper_rl.trainer.build import build_trainer
from hyper_rl.trainer.distributed import run_synchronized
from ._deepseek_v41_ep_worker import _attach
from ._v41_collectives import reset_traffic
from .deepseek_v41_ep import save_json
from .st_evidence import read_json, require


def _gather(value):
    results = [None] * dist.get_world_size()
    dist.all_gather_object(results, value)
    return results


def _observe_training(trainer, output: Path, handles: list) -> None:
    """Observe the normal synchronous trainer without replacing generation or optimization."""
    contract = run_synchronized("read contract", lambda: read_json(output / "contract.json"))
    require(all(item == contract for item in _gather(contract)), "Inconsistent run contracts between nodes")
    case = contract["topology"]
    world = case["nodes"] * case["local"]
    report = run_synchronized("inspect EP", lambda: _attach(trainer, case["ep"], handles, world, probe=True))
    rank = report["rank"]
    local_rank = int(os.environ["LOCAL_RANK"])
    report.update(host=socket.gethostname(), local_rank=local_rank)
    generate = trainer.rollout_manager.generate
    log = trainer._tracker.log

    def observe_generation(*args, **kwargs):
        report["sampled_version"] = trainer.rollout_engine.generation_policy_version()
        return generate(*args, **kwargs)

    def observe_step(metrics, *, step, **kwargs):
        log(metrics, step=step, **kwargs)
        report["served_version"] = trainer.rollout_engine.generation_policy_version()
        report["steps"] = step
        report["metrics"] = {key: float(value) for key, value in metrics.items()}
        reports = _gather(report)

        def persist():
            save_json(output / f"rank-{rank}-step-{step}.json", report)
            if local_rank == 0:
                save_json(output / f"step-{step}.json", {"ranks": reports})

        run_synchronized("save GRPO evidence", persist)
        print(f"DS_RL_STEP rank={rank} step={step} policy={report['sampled_version']}->{report['served_version']} "
              f"traffic={report.get('traffic')} layers={report['layers']}", flush=True)
        for layer in report["layers"].values():
            layer.update(rows=0, calls=0, backward=0)
            layer.pop("local_weights", None)
        reset_traffic(report)

    trainer.rollout_manager.generate = observe_generation
    trainer._tracker.log = observe_step


def main() -> None:
    """Run one full synchronous training lifecycle under torchrun."""
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    trainer = build_trainer(load_config(str(args.config), []))
    handles = []
    try:
        try:
            rank = dist.get_rank()
            _observe_training(trainer, args.output, handles)
        except BaseException as error:
            trainer.lifecycle.fail(error, "deepseek_v41_rl")
            raise
        trainer.train()
        save_json(args.output / f"rank-{rank}.json",
                  {"rank": rank, "steps": trainer.state.global_step, "finished": True})
        print(f"DS_RL_DONE rank={rank} steps={trainer.state.global_step}", flush=True)
    finally:
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    main()
