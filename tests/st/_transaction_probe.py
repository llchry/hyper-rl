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
"""Stage exact crash boundaries for the isolated single-host transaction runner."""
import json
import os
from pathlib import Path
import time
from unittest.mock import patch


def write_event(path, data):
    """Publish a complete witness before notifying the external supervisor."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def reject(manager, output, rank):
    """Exercise the real distributed preflight. A generic launch failure is never a rejection."""
    marker = Path(manager.load_path) / "checkpoint_complete.json"
    try:
        manager.validate_resume()
    except RuntimeError as exc:
        if f"Checkpoint completion manifest is missing: {marker}" not in str(exc):
            raise
        write_event(output / f"reject-{rank}.json", dict(rank=rank, marker=str(marker), reason="missing_manifest"))
        return
    raise AssertionError(f"Incomplete checkpoint passed preflight: {marker}")


def install(stack, backend, trainer, record, output, barrier):
    """Only arm a new, case-local work directory. Never accept a target PID or external checkpoint."""
    job = record["job"]
    manager = trainer.checkpoints
    if manager.output_dir.resolve() != (output / "checkpoints").resolve() or manager.load_path:
        raise ValueError("Fault injection requires a fresh local job")
    target = 2 if job == "tx-first" else 4
    marker = manager.directory(target) / "checkpoint_complete.json"
    rank = record["rank"]
    complete = manager.complete_step
    save = backend.dcp_save
    replacing = False

    def stop(point):
        if rank == 0:
            write_event(output / "hit.json", dict(job=job, step=target, point=point, rank=rank,
                                                 pid=os.getpid(), committed=marker.is_file()))
        # Hold the boundary until the parent terminates this isolated process tree.
        time.sleep(90)
        raise TimeoutError("Fault supervisor did not acknowledge the checkpoint boundary")

    def write(data, **kwargs):
        step = trainer.state.global_step
        if replacing and "model" in data:
            # The production manager must have removed the old marker before writing any new shard.
            barrier()
            stop("overwrite_invalidated")
        if job == "tx-fallback" and step == target and "runtime" in data:
            if rank != 0:
                save(data, **kwargs)
            barrier()
            stop("before_rank0_runtime")
        result = save(data, **kwargs)
        if job == "tx-first" and step == target and "model" in data:
            barrier()
            stop("after_model")
        return result

    def finish(state, **kwargs):
        nonlocal replacing
        complete(state, **kwargs)
        if job == "tx-overwrite" and state.global_step == target:
            if not marker.is_file() or record["saves"][-1] != target:
                raise AssertionError("No valid original marker before overwrite")
            if rank == 0:
                write_event(output / "old-marker.json", json.loads(marker.read_text()))
            barrier()
            replacing = True
            manager.save(state)

    class MetadataOS:
        """Patch only the checkpoint module's os reference, never process-wide os.replace."""

        def __getattr__(self, name):
            return getattr(os, name)

        @staticmethod
        def replace(src, dst):
            os.replace(src, dst)
            if Path(dst) == marker:
                stop("after_replace")

    stack.enter_context(patch.object(backend, "dcp_save", write))
    stack.enter_context(patch.object(manager, "complete_step", finish))
    if job == "tx-post":
        stack.enter_context(patch.object(backend, "os", MetadataOS()))
