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
"""Explicit A3 probe for the initial native checkpoint and an unchanged Actor publication."""
import logging
import os
import sys

import torch

from hyper_rl.config.loader import load_config
from hyper_rl.rollout.base import GenerationRequest, GenerationSettings
from hyper_rl.trainer.build import build_resources
from hyper_rl.trainer.distributed import run_synchronized


def main() -> None:
    """Publish once without an optimizer step and compare greedy tokens and raw probabilities."""
    logging.basicConfig(level=logging.INFO)
    config = load_config(sys.argv[1], sys.argv[2:])
    resources = build_resources(config)
    try:
        tokenizer = resources.tokenizer
        ids = tokenizer.encode("Calculate 12 + 7. Answer:", add_special_tokens=False)
        tokens = torch.tensor([ids], dtype=torch.long, device=resources.device)
        settings = GenerationSettings(
            max_new_tokens=8, temperature=0.0, top_p=1.0, top_k=-1, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, collect_log_probs=True,
        )
        request = GenerationRequest(tokens, torch.ones_like(tokens), settings)
        engine = resources.rollout_engine
        resources.residency.release()
        resources.residency.move(offload=True)
        before = engine.generate(request)
        engine.prepare_for_training()
        resources.residency.move(offload=False)
        resources.publication.publish(1)
        after = engine.generate(request)

        def compare() -> None:
            """Compare only actual generated positions on each participating rank."""
            if (before.worker_policy_version, after.worker_policy_version) != (0, 1):
                raise RuntimeError("Expected rollout version transition 0 -> 1")
            mask = before.response_mask
            if not mask.any() or not torch.equal(mask, after.response_mask):
                raise RuntimeError("Empty or different response masks after IPC publication")
            if not torch.equal(before.sequences, after.sequences):
                raise RuntimeError(f"Greedy tokens changed: {before.sequences.tolist()} -> {after.sequences.tolist()}")
            left, right = before.rollout_log_probs[mask], after.rollout_log_probs[mask]
            if not torch.isfinite(left).all() or not torch.isfinite(right).all():
                raise RuntimeError("Non-finite rollout log probabilities before or after IPC publication")
            delta = (left - right).abs()
            print(f"[DeepSeek V4.1] rank={os.environ['RANK']} reload=0->1 tokens={left.numel()} "
                  f"mean_abs={delta.mean().item()} max_abs={delta.max().item()}", flush=True)
            torch.testing.assert_close(left, right, rtol=0, atol=float(os.environ.get("RELOAD_ATOL", "0.01")))

        run_synchronized("unchanged Actor reload", compare)
    except BaseException as error:
        resources.lifecycle.fail(error, "reload")
        raise
    resources.lifecycle.close()


if __name__ == "__main__":
    main()
