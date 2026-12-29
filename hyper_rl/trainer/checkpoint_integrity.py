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
"""Bind each rank's sampler and DCP payloads to the published training checkpoint."""
import hashlib
from pathlib import Path
from typing import Any, Mapping

CHECKPOINT_SCHEMA = 3


def file_digest(path: Path) -> dict:
    """Stream even multi-GiB shards without materializing another copy."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return {"size": size, "sha256": digest.hexdigest()}


def sampler_settings(config: Mapping, loader: Any) -> dict:
    """Use the effective sampler settings when the training loader exposes them."""
    data, train = config.get("data", {}), config.get("train", {})
    sampler = getattr(loader, "sampler", None)
    return {
        "shuffle": getattr(sampler, "shuffle", data.get("shuffle", True)),
        "seed": getattr(sampler, "seed", train.get("seed")),
        "batch_size": train.get("prompt_batch_size", 1),
        "dataset_size": getattr(sampler, "dataset_size", data.get("max_train_samples")),
        "dp_rank": getattr(sampler, "rank", None),
        "dp_size": getattr(sampler, "world_size", None),
    }


def _payloads(root: Path, rank: int, world: int) -> dict[str, Path]:
    """Assign each model file to one verifier and all local state to its owning rank."""
    excluded = {"extra_state.json", "resolved_config.yaml", "checkpoint_complete.json",
                "async_state.pkl", "async_complete.json"}
    model = sorted(p for p in root.iterdir() if p.is_file() and p.name not in excluded
                   and not p.name.startswith(".checkpoint_complete.json."))
    runtime = sorted(p for p in (root / f"rank_{rank}").rglob("*") if p.is_file())
    if not model or not runtime:
        raise RuntimeError(f"Checkpoint payload missing for rank {rank}")
    return {p.relative_to(root).as_posix(): p for p in model[rank::world] + runtime}


def rank_manifest(root: Path, rank: int, world: int, settings: dict) -> dict:
    """Capture the exact file names, lengths and bytes before the commit marker is written."""
    files = {name: file_digest(p) for name, p in _payloads(root, rank, world).items()}
    return {"rank": rank, "sampler": settings, "files": files}


def verify_rank(root: Path, rank: int, world: int, settings: dict, manifest: dict) -> None:
    """Compare only enumerated local paths. Never open a path supplied by a manifest."""
    owners = manifest.get("shards")
    if not isinstance(owners, list) or len(owners) != world:
        raise RuntimeError("Checkpoint shard manifest is incomplete")
    owner = owners[rank]
    if not isinstance(owner, dict) or owner.get("rank") != rank:
        raise RuntimeError(f"Checkpoint rank mismatch for rank {rank}")
    if owner.get("sampler") != settings:
        raise RuntimeError(f"Checkpoint sampler mismatch on rank {rank}: saved={owner.get('sampler')} active={settings}")
    if file_digest(root / "extra_state.json") != manifest.get("progress_digest"):
        raise RuntimeError("Checkpoint checksum mismatch: extra_state.json")
    actual = _payloads(root, rank, world)
    expected = owner.get("files")
    if not isinstance(expected, dict) or actual.keys() != expected.keys():
        raise RuntimeError(f"Checkpoint file list mismatch on rank {rank}")
    for name, path in actual.items():
        if not isinstance(expected[name], dict) or path.stat().st_size != expected[name].get("size"):
            raise RuntimeError(f"Checkpoint size mismatch: {name}")
        if file_digest(path) != expected[name]:
            raise RuntimeError(f"Checkpoint checksum mismatch: {name}")
