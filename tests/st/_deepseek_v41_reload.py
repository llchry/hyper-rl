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
import json
import logging
import math
import os
from pathlib import Path
import sys

import torch

from hyper_rl.config.loader import load_config
from hyper_rl.rollout.base import GenerationRequest, GenerationSettings
from hyper_rl.trainer.build import build_resources
from hyper_rl.trainer.distributed import run_synchronized
from tests.st.resume_checks import reload_comparison


def _diagnose(resources, request, before):
    """Exercise level-1 wake and two unchanged publications without optimizer updates."""
    engine = resources.rollout_engine
    probes = {"initial": before, "repeat0": engine.generate(request)}
    engine.prepare_for_training()
    engine.prepare_for_rollout()
    probes["wake0"] = engine.generate(request)
    for version in (1, 2):
        engine.prepare_for_training()
        resources.residency.move(offload=False)
        resources.publication.publish(version)
        probes[f"publish{version}"] = engine.generate(request)
        if version == 1:
            probes["repeat1"] = engine.generate(request)

    def report():
        """Persist every comparison before raising a synchronized failure."""
        rank = os.environ["RANK"]
        atol = float(os.environ["RELOAD_ATOL"])
        outputs = {}
        for name, result in probes.items():
            mask = result.response_mask
            outputs[name] = dict(version=result.worker_policy_version, tokens=result.sequences.tolist(),
                                 mask=mask.flatten().tolist(), logprobs=result.rollout_log_probs[mask].tolist())
        comparisons = {}
        for start, end, versions in (
            ("initial", "repeat0", (0, 0)), ("repeat0", "wake0", (0, 0)),
            ("wake0", "publish1", (0, 1)), ("initial", "publish1", (0, 1)),
            ("publish1", "repeat1", (1, 1)), ("repeat1", "publish2", (1, 2)),
        ):
            pair = f"{start}->{end}"
            row = reload_comparison(outputs[start], outputs[end], versions, atol)
            comparisons[pair] = row
            print(f"[reload-diag] rank={rank} {pair} max_abs={row['max_abs']} errors={row['errors']}", flush=True)
        for output in outputs.values():
            output["logprobs"] = [x if math.isfinite(x) else str(x) for x in output["logprobs"]]
        path = Path(os.environ["LOG_DIR"]) / f"reload-rank-{rank}.json"
        data = dict(rank=rank, atol=atol, outputs=outputs, comparisons=comparisons)
        path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        failed = [name for name, row in comparisons.items() if row["errors"]]
        if failed:
            raise AssertionError(f"Reload controls failed: {failed}, see {path}")

    run_synchronized("reload diagnostics", report)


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
        if os.environ.get("RL_ST_RELOAD_DIAG") == "1":
            _diagnose(resources, request, before)
            resources.lifecycle.close()
            return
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
