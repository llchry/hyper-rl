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
"""Exercise the production shard verifier with the A3 mutation helpers on CPU."""
import json
from types import SimpleNamespace

import pytest

from hyper_rl.trainer.checkpoint_integrity import file_digest, rank_manifest, sampler_settings, verify_rank
from tests.st import _checkpoint_errors as errors


@pytest.fixture
def snapshot(tmp_path):
    """Build four owning ranks with a shared model and isolated optimizer payloads."""
    root = tmp_path / "clean"
    root.mkdir()
    (root / "extra_state.json").write_bytes(b'{"global_step":2}')
    (root / ".metadata").write_bytes(b"model metadata")
    header = json.dumps({"w": {"data_offsets": [0, 4]}}).encode()
    (root / "_rank0_.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"data")
    entries = []
    for rank in range(4):
        folder = root / f"rank_{rank}"
        folder.mkdir()
        (folder / f"{rank}.metadata").write_bytes(b"runtime metadata")
        (folder / f"_rank{rank}_.bytes").write_bytes(bytes([rank]) * 4)
        entries.append(rank_manifest(root, rank, 4, {"shuffle": True}))
    manifest = dict(shards=entries, progress_digest=file_digest(root / "extra_state.json"))
    return root, json.loads(json.dumps(manifest))


@pytest.mark.parametrize("case", [5, 6, 13, 14, 15])
def test_preflight_before_deserialization(snapshot, tmp_path, case):
    root, manifest = snapshot
    damaged = tmp_path / "copy"
    if case != 13:
        assert errors._damage(root, damaged, case)
    else:
        damaged = root
    failures = []
    for rank in range(4):
        verify_rank(root, rank, 4, {"shuffle": True}, manifest)
        try:
            verify_rank(damaged, rank, 4, {"shuffle": case != 13}, manifest)
        except RuntimeError as exc:
            failures.append(str(exc))
    assert failures
    # run_synchronized propagates the collected rank errors to every participant.
    outcome = dict(stage="preflight", error=str(failures))
    assert errors.classify(case, [outcome] * 8) == ("PASS", "preflight_rejected")


@pytest.mark.parametrize("change", ["progress", "missing", "owner", "same_name_swap", "model_metadata"])
def test_fail_closed(snapshot, change):
    root, manifest = snapshot
    if change == "progress":
        (root / "extra_state.json").write_bytes(b'{"global_step":3}')
    elif change == "missing":
        del manifest["shards"]
    elif change == "owner":
        manifest["shards"][0]["rank"] = 1
    elif change == "same_name_swap":
        (root / "rank_0/_rank0_.bytes").write_bytes((root / "rank_1/_rank1_.bytes").read_bytes())
    else:
        (root / ".metadata").write_bytes(b"MODEL metadata")
    with pytest.raises(RuntimeError):
        verify_rank(root, 0, 4, {"shuffle": True}, manifest)


def test_effective_settings_and_async_files(snapshot):
    root, manifest = snapshot
    loader = SimpleNamespace(sampler=SimpleNamespace(seed=7, shuffle=False, rank=1, world_size=4, dataset_size=48))
    settings = sampler_settings({"train": {"prompt_batch_size": 2}}, loader)
    assert settings == dict(seed=7, shuffle=False, dp_rank=1, dp_size=4, dataset_size=48, batch_size=2)
    for name in ("async_state.pkl", "async_complete.json", "checkpoint_complete.json", "resolved_config.yaml"):
        (root / name).write_bytes(b"separate protocol")
    for rank in range(4):
        verify_rank(root, rank, 4, {"shuffle": True}, manifest)
