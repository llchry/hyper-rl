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
import hashlib
import logging
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from hyper_rl.config.loader import load_config
from hyper_rl.trainer.build import build_trainer
from hyper_rl.trainer.distributed import run_synchronized
from .deepseek_v41_ep import CASE, require, save_json
from ._v41_collectives import ExchangeProbe, observe_weights


def _observe(stats: dict):
    """Count dispatched states and gradients without retaining outputs or replacing compute."""
    def forward(_module, inputs, output):
        stats["calls"] += 1
        stats["rows"] += int(inputs[0].shape[0])
        if output.requires_grad:
            output.register_hook(backward)

    def backward(_grad):
        stats["backward"] += 1

    return forward


def _attach(trainer: Any, ep: int, handles: list, world: int = CASE.world, *, probe=False) -> dict:
    mesh = trainer.parallel_dims
    rank = dist.get_rank()
    require(dist.get_world_size() == mesh.dp_size == world, f"Expected TP1 and DP{world}")
    require(mesh.ep_size == ep, f"Requested EP{ep}, got EP{mesh.ep_size}")
    report = {"rank": rank, "ep": mesh.ep_size, "edp_shard": mesh.edp_shard_size,
              "group": [rank], "ep_rank": 0, "layers": {}}
    if ep > 1:
        group = mesh.fsdp_moe_mesh.get_group("ep")
        report.update(group=list(dist.get_process_group_ranks(group)), ep_rank=dist.get_rank(group),
                      ep_backend=str(dist.get_backend(group)))
        for name, module in trainer.actor.actor_model.named_modules():
            if not name.endswith(".mlp") or not hasattr(module, "shared_experts"):
                continue
            experts = module.experts
            stats = {"experts": int(experts.local_expert_count), "rows": 0, "calls": 0, "backward": 0}
            report["layers"][name] = stats
            handles.append(experts.register_forward_hook(_observe(stats)))
            if probe:
                handles.append(experts.register_forward_pre_hook(observe_weights(stats)))
        require(bool(handles), "No HyperParallel local V4.1 experts found")
        if probe:
            handles.append(ExchangeProbe(report))
    print(f"DS_EP_INIT {report}", flush=True)
    return report


def _forward(trainer: Any, report: dict) -> None:
    trainer.residency.move(offload=False)
    trainer.actor.actor_model.eval()
    batch = next(iter(trainer.train_dataloader))
    ids, mask = batch["input_ids"], batch["attention_mask"]
    require(ids.shape[0] == 1 and bool(mask.all()), "Expected one unpadded example")
    digest = hashlib.sha256(ids.cpu().numpy().tobytes() + mask.cpu().numpy().tobytes()).hexdigest()
    with torch.no_grad():
        values = trainer.actor.sequence_log_probs(ids.to(trainer.device), mask.to(trainer.device))
    report.update(input_sha256=digest, tokens=ids.shape[1], log_probs=values[0].float().cpu().tolist())


def main() -> None:
    """Use the trainer lifecycle exactly once, including exceptional exits."""
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--rollout", action="store_true")
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--parity-case", default="a")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    logging.getLogger("hyper_rl.utils.monitoring").setLevel(logging.INFO)
    config = load_config(str(args.config), [])
    ep = config["train"]["accelerator"]["ep"]
    trainer = build_trainer(config)
    handles = []
    try:
        try:
            report = run_synchronized("inspect EP", lambda: _attach(trainer, ep, handles, probe=args.parity))
            if args.parity:
                from ._v41_parity import parity

                run_synchronized("EP parity", lambda: parity(trainer, report, args.config.parent, args.parity_case))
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
    finally:
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    main()
