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
"""Isolated CPU experiment using the real prompt sampler and StatefulDataLoader."""
from copy import deepcopy
import hashlib
import json

import torch

from hyper_rl.data.prompts import build_train_dataloader
from tests.st.resume_checks import expected_batch


def _digest():
    return hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()


def _loader(private):
    loader, sampler = build_train_dataloader(
        range(48), list, batch_size=2, rank=0, world_size=8, seed=42,
        shuffle=True, num_workers=0, pin_memory=False,
    )
    if not private:
        # Reproduce the old implicit global draw only in the disposable negative control.
        loader.generator = None
    return loader, sampler


def _tail(loader, sampler, iterator):
    third = next(iterator)
    step3 = _digest()
    if next(iterator, None) is not None:
        raise AssertionError("Unexpected batch before epoch boundary")
    sampler.set_epoch(1)
    fourth = next(iter(loader))
    if [third, fourth] != [expected_batch(i, 0)[1] for i in (3, 4)]:
        raise AssertionError(f"Unexpected prompt order: {third}, {fourth}")
    return dict(step3=step3, step4=_digest())


def experiment(private):
    """Branch after batch two and attribute any extra CPU draw before batch three."""
    torch.random.default_generator.manual_seed(42)
    loader, sampler = _loader(private)
    iterator = iter(loader)
    next(iterator)
    next(iterator)
    saved = deepcopy(loader.state_dict())
    cpu = torch.get_rng_state()
    continuous = _tail(loader, sampler, iterator)
    resumed, restored_sampler = _loader(private)
    resumed.load_state_dict(saved)
    torch.set_rng_state(cpu)
    before = _digest()
    restored = iter(resumed)
    after = _digest()
    restarted = _tail(resumed, restored_sampler, restored)
    return dict(private_generator=private, before_iter=before, after_iter=after, iter_changed=before != after,
                continuous=continuous, resumed=restarted, tails_equal=continuous == restarted)


def main():
    """Print both observations even if the runtime does not reproduce the suspected drift."""
    original = torch.get_rng_state()
    try:
        for private in (False, True):
            result = experiment(private)
            print("[loader-rng]", json.dumps(result), flush=True)
            if private and (result["iter_changed"] or not result["tails_equal"]):
                raise AssertionError("Production loader changed the global CPU RNG on resume")
    finally:
        torch.set_rng_state(original)


if __name__ == "__main__":
    main()
