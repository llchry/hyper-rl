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
"""Check ownership, error propagation and isolation across local rollout servers."""

from unittest import TestCase
from unittest.mock import Mock, call, patch

from hyper_rl.trainer.build import _validate_node_rollouts
from hyper_rl.weight_sync.ipc import IPCWeightTransport
from hyper_rl.weight_sync.sync import NodeRolloutControl


class TestNodeRollout(TestCase):
    """Exercise two simulated hosts with overlapping device IDs."""

    def test_host_layout(self):
        """Reject duplicate hosts, wrong ranks and inconsistent local device maps."""
        metadata = [(f"host-{i // 2}", i % 2, ("2", "127.0.0.1", 18501, "0,1")) for i in range(4)]
        _validate_node_rollouts(metadata, 2)
        for row, message in (
            (metadata[1], "distinct host"),
            (metadata[2], "LOCAL_RANK"),
            (("host-1", 1, ("2", "127.0.0.1", 18501, "1,0")), "same full physical"),
            (("host-1", 1, ("2", "127.0.0.1", 18502, "0,1")), "same endpoint"),
        ):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, message):
                _validate_node_rollouts(metadata[:3] + [row], 2)

    @patch("hyper_rl.weight_sync.sync.dist")
    def test_ipc_local_only(self, dist):
        """Do not exchange device identities or producer handles across hosts."""
        dist.get_world_size.return_value = 4
        dist.get_rank.return_value = 2
        dist.new_group.side_effect = ["first", "second"]
        control = NodeRolloutControl(2)
        self.assertEqual(dist.new_group.call_args_list, [call(ranks=[0, 1]), call(ranks=[2, 3])])
        transport = IPCWeightTransport(data_parallel_size=2, node_control=control)
        dist.all_gather_object.side_effect = lambda out, value, group: out.__setitem__(slice(None), [value, "peer"])
        self.assertEqual(transport._gather_local("handle"), ["handle", "peer"])
        self.assertEqual(dist.all_gather_object.call_args.kwargs, {"group": "second"})

    @patch("hyper_rl.weight_sync.sync.dist")
    def test_publication(self, dist):
        """Only local leaders publish, rank disagreement and RPC errors reach every worker."""
        dist.get_world_size.return_value = 4
        for rank in range(4):
            dist.get_rank.return_value = rank
            control = NodeRolloutControl(2)
            callback = Mock(return_value=2)

            # Every rank participates in one error exchange and one value exchange.
            def exchange(*rows):
                replies = iter(rows)

                def fill(out, _value):
                    out[:] = next(replies)

                return fill

            dist.all_gather_object.side_effect = exchange([None] * 4, [2, None, 2, None])
            self.assertEqual(control.call("commit", callback), 2)
            self.assertEqual(callback.call_count, int(rank in (0, 2)))
            dist.all_gather_object.side_effect = exchange([None] * 4, [2, None, 1, None])
            with self.assertRaisesRegex(RuntimeError, "disagreement"):
                control.call("commit", callback)
            dist.all_gather_object.side_effect = exchange([None, None, "RPC failed", None])
            with self.assertRaisesRegex(RuntimeError, "RPC failed"):
                control.call("commit", callback)
