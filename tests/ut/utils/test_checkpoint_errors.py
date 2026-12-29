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
"""CPU regression checks for damaged checkpoint fixtures and evidence classification."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.st import _checkpoint_errors as errors


def _source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    errors.write_event(source / errors.MARKER, dict(schema=2, world_size=8, step=2, critic=False,
                       optimizer_parallel_topology={"tp": 1}, optimizer_fp32_main_params=True))
    errors.write_event(source / errors.PROGRESS, {"global_step": 2})
    return source


@pytest.mark.parametrize("case", errors.PREFLIGHT)
def test_preflight_views(case, tmp_path):
    source = _source(tmp_path)
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    if case == 4:
        (source / "rank_3").mkdir()
    target = tmp_path / "view"
    errors._view(source, target, case)
    if case == 1:
        assert not target.exists()
    elif case < 5:
        assert not (target / {2: errors.MARKER, 3: errors.PROGRESS, 4: "rank_3"}[case]).exists()
    else:
        file = errors.PROGRESS if case == 8 else errors.MARKER
        assert (target / file).read_bytes() != before[file]
    assert all((source / name).read_bytes() == data for name, data in before.items())
    outcomes = [dict(stage="preflight", error=errors.PREFLIGHT[case])] * 8
    assert errors.classify(case, outcomes)[0] == "PASS"
    assert errors.classify(case, outcomes[:-1])[0] == "INCONCLUSIVE"
    outcomes[3] = dict(stage="accepted")
    assert errors.classify(case, outcomes)[0] == "FAIL"


@pytest.mark.parametrize("case", [5, 6, 14, 15])
def test_damage_is_private(case, tmp_path):
    source = _source(tmp_path)
    for rank in (0, 1, 3):
        folder = source / f"rank_{rank}"
        folder.mkdir()
        (folder / f"{rank}.metadata").write_bytes(bytes([rank]))
        (folder / f"_rank{rank}_.bytes").write_bytes(bytes([rank]))
    header = json.dumps({"w": {"data_offsets": [0, 4]}}).encode()
    model = source / "_rank0_.safetensors"
    model.write_bytes(len(header).to_bytes(8, "little") + header + b"abcd")
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    target = tmp_path / "copy"
    mutation = errors._damage(source, target, case)
    assert all(p.read_bytes() == data for p, data in before.items())
    if case in (5, 6):
        assert (target / mutation["file"]).stat().st_size == 0
        assert errors.classify(case, [dict(stage="load", error="EOFError")] * 8)[0] == "PASS"
    elif case == 14:
        assert (target / "rank_0/0.metadata").read_bytes() == b"\x01"
        assert (target / "rank_1/_rank0_.bytes").read_bytes() == b"\x00"
    else:
        edited = (target / model.name).read_bytes()
        assert len(edited) == len(before[model])
        assert edited[-4:] == b"`bcd"
    assert errors.classify(case, [dict(stage="load", error="NPU OOM")] * 8)[0] == "INCONCLUSIVE"


@pytest.mark.parametrize("case", [5, 6, 13, 14, 15])
def test_silent_load_fails(case):
    control = [dict(result=dict(stage="loaded", samples=[rank]), dp=rank, S1=rank) for rank in range(8)]
    changed = control.copy()
    changed[0] = dict(result=dict(stage="loaded", samples=[1]), dp=0, S1=1)
    assert errors._evaluate(case, changed, control)[0] == "FAIL"


def test_probe_restores_config(tmp_path):
    manager = SimpleNamespace(config={"load_path": "clean"})
    record = {"job": "tx-err-meta"}

    def validate():
        case = int(Path(manager.config["load_path"]).parent.name)
        raise RuntimeError(errors.PREFLIGHT[case])

    manager.validate_resume = validate
    errors.probe(SimpleNamespace(checkpoints=manager), record, tmp_path / "tx-err-meta")
    assert manager.config == {"load_path": "clean"}
    for case in errors.PREFLIGHT:
        assert errors._evaluate(case, [record] * 8, [])[0] == "PASS"
