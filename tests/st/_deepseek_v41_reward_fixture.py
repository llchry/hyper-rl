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
"""Test-only GSM8K environment for exercising GRPO with nonzero group advantages."""
from dataclasses import replace

from examples.gsm8k.agent import GSM8KSingleTurnEnvironment
from hyper_rl.agentic.core.types import Action, Transition, TurnContext
from hyper_rl.agentic.envs.environment import ENVIRONMENTS


@ENVIRONMENTS.register("deepseek_v41_reward_fixture")
class DeepSeekV41RewardFixture(GSM8KSingleTurnEnvironment):
    """Assign rewards by the sample index within each prompt, independent of completion order."""

    async def step(self, action: Action, context: TurnContext) -> Transition:
        """Keep real correctness for monitoring while training on the fixture reward."""
        result = await super().step(action, context)
        reward = (0.0, 1.0, 2.0, 3.0)[context.episode.sample_index]
        components = {**result.info["reward_components"], "fixture": reward}
        info = {**result.info, "reward_components": components, "reward_scorer": f"{__name__}.DeepSeekV41RewardFixture"}
        return replace(result, reward=reward, info=info)
