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
"""Observe completed HP eager HCCL exchanges, excluding integer routing metadata."""

from contextlib import ExitStack
from threading import local
from unittest.mock import patch

import torch.distributed as dist

from .st_evidence import require


def reset_traffic(report):
    """Start a fresh accounting interval for the next optimizer step."""
    if report["ep"] > 1:
        report["traffic"] = {phase: {"calls": 0, "sent": [0] * report["ep"], "received": [0] * report["ep"]}
                             for phase in ("forward", "backward")}


class ExchangeProbe:
    """Keep HyperParallel's forward and inverse autograd exchange implementations intact."""

    def __init__(self, report):
        from hyper_parallel.distributed.expert_parallel.collectives import _EPAllToAllUneven as exchange

        self.stack = ExitStack()
        reset_traffic(report)
        forward, backward = exchange.forward, exchange.backward
        state = local()

        def observe(ctx, x, send_counts, recv_counts, group):
            output = forward(ctx, x, send_counts, recv_counts, group)
            if x.is_floating_point() and dist.get_process_group_ranks(group) == report["group"]:
                phase = "backward" if getattr(state, "inverse", False) else "forward"
                row = report["traffic"][phase]
                row["calls"] += 1
                for i, (sent, received) in enumerate(zip(send_counts, recv_counts, strict=True)):
                    row["sent"][i] += int(sent)
                    row["received"][i] += int(received)
            return output

        def inverse(ctx, grad_output):
            state.inverse = True
            try:
                return backward(ctx, grad_output)
            finally:
                state.inverse = False

        self.stack.enter_context(patch.object(exchange, "forward", staticmethod(observe)))
        self.stack.enter_context(patch.object(exchange, "backward", staticmethod(inverse)))

    def remove(self):
        """Restore the worker's original autograd functions."""
        self.stack.close()


def observe_weights(stats):
    """Record the expert dimension of the local tensors used in the actual MoE call."""
    def record(experts, _args):
        shapes = {}
        for name in ("gate_up_proj", "down_proj"):
            weight = getattr(experts, name)
            if hasattr(weight, "to_local"):
                weight = weight.to_local()
            shapes[name] = list(weight.shape)
            require(weight.ndim == 3 and weight.shape[0] == stats["experts"], f"Unsharded local weights {shapes}")
        stats["local_weights"] = shapes

    return record
