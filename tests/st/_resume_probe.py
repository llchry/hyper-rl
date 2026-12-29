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
"""Worker-only observation of production SyncTrainer and DCP boundaries."""

from contextlib import ExitStack
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from hyper_rl.trainer import checkpoint as backend
from hyper_rl.trainer.sync import SyncTrainer
from tests.st._resume_diagnostics import adam_progress, adam_snapshot, fp32_layout, rng_event, trace_loader
from tests.st.resume_checks import digest


def _versions():
    result = {}
    for key in ("torch", "torch-npu", "torchdata", "transformers", "hyper-parallel", "vllm", "vllm-ascend"):
        try:
            result[key] = version(key)
        except PackageNotFoundError:
            result[key] = None
    return result


def _describe(value):
    """Reduce one local shard at a time without retaining model storage."""
    if isinstance(value, torch.Tensor):
        local = getattr(value, "_local_tensor", value).detach().cpu().contiguous()
        raw = local.reshape(-1).view(torch.uint8).numpy()
        return {"shape": list(local.shape), "dtype": str(local.dtype),
                "sha256": hashlib.sha256(raw).hexdigest()}
    if isinstance(value, dict):
        return {repr(key): _describe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return {"type": type(value).__name__, "items": [_describe(item) for item in value]}
    if isinstance(value, bytes):
        return {"bytes": hashlib.sha256(value).hexdigest()}
    if value is None or isinstance(value, (int, float, str, bool)):
        return value
    raise TypeError(f"Unsupported checkpoint evidence type {type(value)}")


def _rng(trainer):
    resources = trainer.checkpoints.resources
    return {"cpu_rng": torch.get_rng_state(), "device_rng": resources.device_handle.get_rng_state(trainer.device)}


def _next_rng(trainer, state):
    outputs = {}
    for key, device in (("cpu_rng", "cpu"), ("device_rng", trainer.device)):
        generator = torch.Generator(device=device)
        generator.set_state(state[key].cpu())
        outputs[key] = _describe(torch.rand(8, device=device, generator=generator))
    return outputs


def _runtime(trainer, state):
    evidence = {key: _describe(value) for key, value in state.items()}
    evidence["next_rng"] = _next_rng(trainer, state)
    return evidence


def _progress(state):
    return {key: getattr(state, key) for key in ("global_step", "epoch", "consumed_samples", "consumed_tokens")}


def _model(trainer):
    return _describe(trainer.actor.actor_model.state_dict())


def _lr(trainer):
    return [float(group["lr"]) for group in trainer.actor.optimizer.param_groups]


def _install(stack, trainer, record, transaction_dir=None):
    """Use the existing serialization and decode calls as the S0 and S1 observation points."""
    manager = trainer.checkpoints
    state = trainer.state
    actor = trainer.actor
    engine = trainer.rollout_engine
    row = {}
    original_save, original_load = backend.dcp_save, backend.dcp_load
    original_begin, original_step = manager.begin, trainer._train_step
    original_complete = manager.complete_step
    original_commit = manager._write_metadata
    original_generate, original_update = trainer.rollout_manager.generate, actor.update
    original_publish, original_opt = engine.update_weights, actor._optimizer_step
    original_next = trainer._next_batch
    capture = 4 if record["job"] == "tx-post" else 2
    restart = int(Path(manager.load_path).name.split("_")[-1]) if transaction_dir and manager.load_path else 2
    initial_rng = _describe(_rng(trainer))
    initial_model = digest(_model(trainer))
    initial_lr = _lr(trainer)
    record.update(cpu_trace=[], adam=[], adam_advanced=False)

    def mark(name):
        rng_event(record["cpu_trace"], name, state.global_step,
                  lambda: _describe(torch.get_rng_state())["sha256"])

    stack.enter_context(trace_loader(trainer.train_dataloader, mark))

    def rng_snapshot():
        state_now = _rng(trainer)
        snapshot = _runtime(trainer, state_now)
        record["probe_neutral"] &= _describe(state_now) == _describe(_rng(trainer))
        return snapshot

    def complete(current, **kwargs):
        # C stops at this commit. Only this test stimulus touches the live generators.
        if record["job"] == "C" and current.global_step == 2:
            before = rng_snapshot()
            torch.rand(8, device="cpu")
            torch.rand(8, device=trainer.device)
            record["rng_control"] = dict(before=before, advanced=rng_snapshot())
        return original_complete(current, **kwargs)

    def save(data, **kwargs):
        if state.global_step == capture and "model" in data:
            record["S0"] = {"model": _describe(data["model"]), "progress": _progress(state)}
        return original_save(data, **kwargs)

    def commit(directory, current):
        original_commit(directory, current)
        record["saves"].append(current.global_step)

    def serialize(data):
        if state.global_step == capture and not (transaction_dir and manager.load_path):
            before = _describe(_rng(trainer))
            record["S0"].update(_runtime(trainer, data))
            record["fp32"] = fp32_layout(actor, data["optimizer"], _describe)
            if transaction_dir:
                from tests.st._transaction_probe import write_event
                write_event(transaction_dir / f"saved-{record['rank']}.json",
                            dict(rank=record["rank"], dp=record["dp"], step=capture, lr=_lr(trainer),
                                 fp32=record["fp32"], state=record["S0"]))
            record["probe_neutral"] &= before == _describe(_rng(trainer))
        return pickle.dumps(data)

    def load(data, **kwargs):
        result = original_load(data, **kwargs)
        if "model" in data:
            progress = Path(manager.load_path, "extra_state.json")
            record["S1"] = {"model": _describe(data["model"]), "progress": json.loads(progress.read_text())}
        else:
            record["S1"].update(_runtime(trainer, data["runtime"]))
        return result

    def begin(current):
        nonlocal initial_model, initial_lr
        if record["job"] == "D":
            record["rng_control"] = dict(pre_load=rng_snapshot())
        original_begin(current)
        if record["job"].startswith("tx-err-"):
            record["begin_returned"] = True
        mark("begin.after")
        if manager.load_path:
            rng = _rng(trainer)
            exported = manager._optimizer_state_dict()
            record["fp32"] = fp32_layout(actor, exported, _describe)
            restored = _runtime(trainer, dict(rng, optimizer=exported,
                                              scheduler=actor.lr_scheduler.state_dict()))
            restored.update(model=_model(trainer), progress=_progress(current))
            record["S2"] = restored
            initial_model = digest(restored["model"])
            initial_lr = _lr(trainer)
            record["probe_neutral"] &= _describe(rng) == _describe(_rng(trainer))

    def next_batch(iterator):
        # The trainer has already created the iterator. Do not create or advance a second one.
        if manager.load_path and "dataloader" not in record["S2"]:
            before = _describe(_rng(trainer))
            record["S2"]["dataloader"] = _describe(trainer.train_dataloader.state_dict())
            record["probe_neutral"] &= before == _describe(_rng(trainer))
        mark("next.before")
        result = original_next(iterator)
        mark("next.after")
        return result

    def publish(snapshot):
        if manager.load_path and not record["steps"] and snapshot.version == restart:
            same = snapshot.payload is actor.actor_model and digest(_model(trainer)) == initial_model
            mark("publish.before")
            result = original_publish(snapshot)
            mark("publish.after")
            record["publication"] = [snapshot.version, same]
            return result
        return original_publish(snapshot)

    def generate(prompt_records, policy_version):
        mark("generate.before")
        rng = _rng(trainer)
        row.update(owner=bool(engine.is_request_owner), requested=policy_version,
                   admitted=engine.policy_version, rng=_describe(rng),
                   next_rng=_next_rng(trainer, rng))
        record["probe_neutral"] &= row["rng"] == _describe(_rng(trainer))
        return original_generate(prompt_records=prompt_records, policy_version=policy_version)

    def update(experience):
        mask = experience.action_mask.detach().bool()
        row.update(tokens=_describe(experience.sequences), mask=_describe(mask),
                   attention=_describe(experience.attention_mask),
                   responses=int(mask.any(dim=1).sum().item()), valid_tokens=int(mask.sum().item()),
                   served=[item.worker_policy_version for item in experience.trajectories],
                   trajectory_ids=[item.trajectory_id for item in experience.trajectories])
        result = original_update(experience)
        row.update(loss=float(result.total_loss), grad_norm=float(result.gradient_norm))
        return result

    def optimizer_step():
        row["lr"].append(_lr(trainer))
        before = adam_snapshot(actor.optimizer, False)
        result = original_opt()
        after = adam_snapshot(actor.optimizer, True)
        status = adam_progress(before, after, fresh=not manager.load_path and not record["adam"])
        record["adam"].append(dict(step=state.global_step + 1, before=before, after=after, status=status))
        if state.global_step == (restart if manager.load_path else 1):
            record["adam_advanced"] |= status == "advanced"
        return result

    def train_step(batch):
        row.clear()
        row.update(lr=[], samples=batch["sample_indices"], prompt_ids=batch["prompt_ids"],
                   prompt=_describe([batch["input_ids"], batch["attention_mask"]]))
        original_step(batch)
        step = state.global_step
        row.update(step=step, epoch=state.epoch, published=engine.policy_version, after_lr=_lr(trainer))
        record["steps"].append(dict(row))
        record["lr_changed"] |= row["after_lr"] != initial_lr
        if step == (restart + 1 if manager.load_path else 2):
            record["updated"] = digest(_model(trainer)) != initial_model
            record["rng_used"] = initial_rng != _describe(_rng(trainer))
        if step % 2 == 0:
            directory = manager.directory(step)
            marker = json.loads((directory / "checkpoint_complete.json").read_text())
            if (marker["step"] != step or marker["world_size"] != dist.get_world_size()
                    or not marker["optimizer_fp32_main_params"]
                    or not (directory / f"rank_{dist.get_rank()}").is_dir()):
                raise RuntimeError(f"Incomplete or incompatible commit at {directory}")
            if not record["saves"] or record["saves"][-1] != step:
                raise RuntimeError("Stop requested before all ranks acknowledged the checkpoint")
            if transaction_dir and step == 2 and record["rank"] == 0:
                from tests.st._transaction_probe import write_event
                from tests.st.checkpoint_resume import _identity
                write_event(transaction_dir / "identity.json", _identity(directory))
            if record["job"] in ("C", "tx-retry") and step == 2:
                dist.barrier()
                state.max_steps = step

    for obj, key, wrapper in (
        (backend, "pickle", SimpleNamespace(dumps=serialize)), (backend, "dcp_save", save),
        (backend, "dcp_load", load), (manager, "_write_metadata", commit), (manager, "begin", begin),
        (manager, "complete_step", complete), (trainer, "_next_batch", next_batch),
        (engine, "update_weights", publish), (trainer.rollout_manager, "generate", generate),
        (actor, "update", update), (actor, "_optimizer_step", optimizer_step), (trainer, "_train_step", train_step),
    ):
        stack.enter_context(patch.object(obj, key, wrapper))


def observe(job, output, entry, *, world=8):
    """Install probes only inside one dedicated training rank and restore all wrappers on exit."""
    original = SyncTrainer.train

    def train(trainer):
        target = Path(output) / f"rank_{dist.get_rank()}.json"
        maximum = trainer.state.max_steps
        record = dict(job=job, rank=dist.get_rank(), dp=int(trainer.parallel_dims.dp_rank),
                      steps=[], saves=[], max_steps=maximum, closed=False, lr_changed=False, probe_neutral=True,
                      hardware=torch.npu.get_device_name(trainer.device),
                      versions=_versions())
        if trainer.evaluator is not None or trainer.checkpoints.config.get("save_final", True):
            raise ValueError("Disable evaluation and final export for controlled loop termination")
        if world == 16:
            mesh = trainer.parallel_dims
            record["expert_mesh"] = [int(mesh.ep_size), int(mesh.ep_rank), int(mesh.edp_shard_size)]
        transaction = job.startswith("tx-")
        if (maximum != (10 if transaction else 4) or len(trainer.train_dataloader) != 3
                or trainer.parallel_dims.dp_size != world or dist.get_world_size() != world):
            raise ValueError("Unexpected training horizon, batches per epoch or DP size")
        if job == "tx-reject":
            from tests.st._transaction_probe import reject
            try:
                reject(trainer.checkpoints, Path(output), record["rank"])
            finally:
                trainer.lifecycle.close()
            return
        try:
            with ExitStack() as stack:
                _install(stack, trainer, record, Path(output) if transaction else None)
                if job in ("tx-first", "tx-fallback", "tx-overwrite", "tx-post"):
                    from tests.st._transaction_probe import install
                    install(stack, backend, trainer, record, Path(output), dist.barrier)
                if job.startswith("tx-err-"):
                    from tests.st._checkpoint_errors import probe
                    try:
                        probe(trainer, record, Path(output))
                    finally:
                        trainer.lifecycle.close()
                else:
                    original(trainer)
                record["closed"] = True
        finally:
            trainer.state.max_steps = maximum
            target.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")

    with patch.object(SyncTrainer, "train", train):
        entry()
