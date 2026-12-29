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
"""MN-001: real HCCL, distributed weights and rank-local Adam, without a rollout service."""
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
from types import SimpleNamespace
import uuid

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401  # Register the NPU backend before importing HyperParallel.

from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_rl.data.prompts import build_train_dataloader
from hyper_rl.trainer import checkpoint as backend
from hyper_rl.trainer.checkpoint import CheckpointResources, RLCheckpointManager
from hyper_rl.trainer.distributed import run_synchronized
from tests.st._resume_probe import _describe, _versions
from tests.st._transaction_probe import write_event


class _ActorShard:
    """Expose one local row block of a logical 128 x 8 weight to the native DCP planner."""

    def __init__(self, layer, mesh):
        self.layer = layer
        self.mesh = mesh

    def state_dict(self):
        return {"weight": DTensor.from_local(self.layer.weight.detach(), self.mesh, [Shard(0)])}

    def load_state_dict(self, state):
        self.layer.load_state_dict({"weight": state["weight"].to_local()})


def _reject(manager, path, reason, evidence):
    """Only accept the exact distributed preflight failure."""
    with patch.object(manager, "config", dict(manager.config, load_path=str(path))):
        try:
            manager.validate_resume()
        except RuntimeError as exc:
            if reason not in str(exc):
                raise
            write_event(evidence, dict(rank=dist.get_rank(), reason=reason, path=str(path)))
            return
    raise AssertionError(f"Unexpected acceptance of {path}")


def _crash(manager, state, root, rank):
    """Pause rank 8 ahead of runtime IO. The node 1 supervisor kills its own job first."""
    original = backend.dcp_save

    def save(data, **kwargs):
        if "runtime" not in data:
            return original(data, **kwargs)
        if rank != 8:
            original(data, **kwargs)
        dist.barrier()
        if rank == 8:
            write_event(root / "crash/hit.json", dict(rank=rank, pid=os.getpid(), step=state.global_step))
        time.sleep(150)
        raise TimeoutError("Fault supervisor missed the rank 8 boundary")

    with patch.object(backend, "dcp_save", save):
        manager.save(state)


def _run(root, phase, node, local, case):
    rank = dist.get_rank()
    world = 8 if phase == "reject" else 16
    if dist.get_world_size() != world or rank != node * 8 + local or int(os.environ["LOCAL_WORLD_SIZE"]) != 8:
        raise RuntimeError("Unexpected distributed worker topology")
    mesh = init_device_mesh("npu", (world,), mesh_dim_names=("dp",))
    device = torch.device("npu", local)
    restoring = phase != "save"
    torch.manual_seed(123 + rank + (1000 if restoring else 0))
    layer = torch.nn.Linear(8, 8, bias=False, device=device, dtype=torch.float32)
    optimizer = torch.optim.Adam(layer.parameters(), lr=0.01, foreach=False)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
    loader, sampler = build_train_dataloader(
        range(96), list, batch_size=2, rank=rank, world_size=world,
        seed=42, shuffle=True, num_workers=0, pin_memory=False,
    )
    state = SimpleNamespace(global_step=0, epoch=0, consumed_samples=0, consumed_tokens=0, max_steps=3)
    actor = SimpleNamespace(actor_model=_ActorShard(layer, mesh), optimizer=optimizer, lr_scheduler=scheduler)
    resources = CheckpointResources(actor=actor, critic=None, state=state, train_dataloader=loader,
                                    device=device, device_handle=torch.npu, tokenizer=None, model_registration=None)
    source = "middle" if case == 5 and phase == "restore" else "save"
    step = 1 if phase == "middle" else 2
    path = root / source / "checkpoints" / f"step_{step}"
    config = dict(output_dir=str(root / phase / "checkpoints"), save_steps=2, save_final=False,
                  load_path=str(path) if restoring else None)
    resolved = dict(data=dict(shuffle=True, max_train_samples=96),
                    train=dict(seed=42, prompt_batch_size=2, accelerator=dict(dp_shard=world), checkpoint=config))
    manager = RLCheckpointManager(resources, config, resolved, run_synchronized)

    if phase == "reject":
        _reject(manager, path, "Checkpoint world size does not match the active job: checkpoint=16, active=8",
                root / phase / f"rank_{rank}.json")
        return
    if case == 4 and phase == "restore":
        invalid = root / "crash/checkpoints/step_3"
        _reject(manager, invalid, f"Checkpoint completion manifest is missing: {invalid}/checkpoint_complete.json",
                root / phase / f"reject_{rank}.json")

    def rng():
        return dict(cpu=_describe(torch.get_rng_state()), npu=_describe(torch.npu.get_rng_state(device)))

    def snapshot():
        moment = optimizer.state[layer.weight]
        return dict(model=_describe(layer.weight), optimizer=_describe(optimizer.state_dict()),
                    scheduler=_describe(scheduler.state_dict()), lr=optimizer.param_groups[0]["lr"],
                    progress=vars(state).copy(), loader=_describe(loader.state_dict()), rng=rng(),
                    adam_step=int(moment["step"].item()), active=bool(moment["exp_avg"].abs().sum().item() > 0))

    def update(iterator):
        samples = next(iterator)
        cpu = torch.rand(8)
        npu = torch.rand(8, device=device)
        # Use an exactly representable cross-node sum and a local trainable block.
        total = torch.tensor([sum(samples)], dtype=torch.float32, device=device)
        dist.all_reduce(total)
        inputs = (cpu.to(device) + npu + total / 4096).reshape(1, 8)
        optimizer.zero_grad(set_to_none=True)
        loss = layer(inputs).square().mean()
        if not torch.isfinite(loss).item():
            raise RuntimeError("Nonfinite test loss")
        loss.backward()
        optimizer.step()
        scheduler.step()
        state.global_step += 1
        return dict(samples=samples, cpu=_describe(cpu), npu=_describe(npu), total=int(total.item()))

    record = dict(phase=phase, node=node, local=local, rank=rank, process=uuid.uuid4().hex,
                  versions=_versions(), initial_model=_describe(layer.weight), initial_rng=rng())
    if restoring:
        manager.validate_resume()
        manager.begin(state)
    sampler.set_epoch(state.epoch)
    iterator = iter(loader)
    if not restoring:
        record["prefix"] = [update(iterator)]
        if case == 5:
            record["first"] = snapshot()
            manager.save(state)
        record["prefix"].append(update(iterator))
    elif phase == "middle":
        record["first"] = snapshot()
        record["second"] = update(iterator)
    record["boundary"] = snapshot()
    if not restoring or phase == "middle":
        manager.save(state)
    record["next"] = update(iterator)
    record["final"] = snapshot()
    if phase == "crash":
        _crash(manager, state, root, rank)
    write_event(root / phase / f"rank_{rank}.json", record)
    dist.barrier()


if __name__ == "__main__":
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl")
    try:
        _run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), local_rank, int(os.environ.get("MN_CASE", "1")))
    finally:
        dist.destroy_process_group()
