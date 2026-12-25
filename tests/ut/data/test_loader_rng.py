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
"""Real CPU StatefulDataLoader tests for synchronous and asynchronous prompt iteration."""
from copy import deepcopy
import random
from types import SimpleNamespace

import pytest
import torch

from hyper_rl.data.prompts import PromptDataset, StatefulPromptSource, build_train_dataloader


@pytest.fixture(autouse=True)
def _restore_cpu():
    """Contain the intentional training draws and the legacy control in each test."""
    state = torch.get_rng_state()
    torch.random.default_generator.manual_seed(71)
    try:
        yield
    finally:
        torch.set_rng_state(state)


def _loader(workers=0):
    return build_train_dataloader(range(48), list, batch_size=2, rank=1, world_size=8,
                                  seed=42, shuffle=True, num_workers=workers, pin_memory=False)


def _iterator(loader, sampler, epoch):
    before = torch.get_rng_state()
    sampler.set_epoch(epoch)
    assert loader.generator.initial_seed() == 42 + epoch, epoch
    private = loader.generator.get_state()
    iterator = iter(loader)
    assert torch.equal(before, torch.get_rng_state()), epoch
    assert not torch.equal(private, loader.generator.get_state()), epoch
    return iterator


def _run(stops):
    loader, sampler = _loader()
    epoch = 0
    iterator = _iterator(loader, sampler, epoch)
    observations = []
    for step in range(1, 13):
        batch = next(iterator, None)
        if batch is None:
            epoch += 1
            iterator = _iterator(loader, sampler, epoch)
            batch = next(iterator)
        order = list(range(48))
        random.Random(42 + epoch).shuffle(order)
        offset = (step - 1) % 3 * 16 + 1
        assert batch == [order[offset], order[offset + 8]], (step, batch)
        observations.append((epoch, batch, bytes(loader.generator.get_state().tolist()),
                             bytes(torch.get_rng_state().tolist()), torch.rand(2).tolist()))
        if step in stops:
            saved = deepcopy(loader.state_dict())
            cpu = torch.get_rng_state()
            private = loader.generator.get_state()
            loader, sampler = _loader()
            loader.load_state_dict(saved)
            assert torch.equal(cpu, torch.get_rng_state()), step
            iterator = _iterator(loader, sampler, epoch)
            assert torch.equal(private, loader.generator.get_state()), step
    return observations


@pytest.mark.parametrize("stops", [(1,), (2,), (3,), (4,), (5,), (8,), (2, 5, 8), (3, 6, 9)])
def test_epoch_resume(stops):
    """At the last batch, allow the normal next() to observe exhaustion after restore."""
    cpu = torch.get_rng_state()
    reference = _run(())
    torch.set_rng_state(cpu)
    assert reference == _run(stops), stops


def test_private_loader_ownership():
    """Independent loaders and epoch changes must never reseed the global CPU stream."""
    cpu = torch.get_rng_state()
    first, sampler = _loader()
    second, _ = _loader()
    assert torch.equal(cpu, torch.get_rng_state())
    assert first.generator is not second.generator
    assert first.generator is not torch.random.default_generator
    _iterator(first, sampler, 2)
    assert second.generator.initial_seed() == 42
    torch.rand(1)
    assert not torch.equal(cpu, torch.get_rng_state()), "Training draws must remain visible"


def test_legacy_loader_checkpoint():
    """Old checkpoints have no private generator field. Preserve progress, not old RNG history."""
    old, sampler = _loader()
    old.generator = None
    sampler.set_epoch(1)
    iterator = iter(old)
    next(iterator)
    saved = deepcopy(old.state_dict())
    expected = next(iterator)
    new, restored = _loader()
    new.load_state_dict(saved)
    assert next(_iterator(new, restored, 1)) == expected


def test_async_prompt_source(monkeypatch):
    """Run real source initialization, restoration and epoch rollover with a tiny map dataset."""
    data = [dict(sample_index=i, input_ids=torch.tensor([i]), attention_mask=torch.ones(1),
                 prompt=str(i), source_prompt=str(i), ground_truth=str(i)) for i in range(3)]
    monkeypatch.setattr(PromptDataset, "from_config", staticmethod(lambda config, tokenizer: data))
    tokenizer = SimpleNamespace(pad_token_id=0)
    cpu = torch.get_rng_state()
    source = StatefulPromptSource({}, tokenizer, 42)
    control = StatefulPromptSource({}, tokenizer, 42)
    for step in range(1, 13):
        assert source.next_record().prompt_id == control.next_record().prompt_id, step
        assert source.epoch == control.epoch == (step - 1) // 3, step
        if step in (2, 3, 5, 8):
            source = StatefulPromptSource({}, tokenizer, 42, deepcopy(source.state_dict()))
        assert torch.equal(source.loader.generator.get_state(), control.loader.generator.get_state()), step
        assert torch.equal(torch.get_rng_state(), cpu), step
