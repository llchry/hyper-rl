# Hyper-RL 功能导航

[English](rl-navigation.md) | **简体中文**

路径相对 ``；`tests/ut/` 相对仓库根目录。

| 功能 | 配置/入口 | 实现 | 验证 |
| --- | --- | --- | --- |
| 构建与支持矩阵 | `scripts/train_rl.py`、本次 YAML | `hyper_rl/config/loader.py`、`hyper_rl/config/`、`hyper_rl/trainer/build.py` | `tests/ut/trainer/test_config_runtime.py` |
| 显式替换规则 | `train.plan_overrides`、角色 overrides | `hyper_rl/config/resolve.py`、`hyper_rl/workers/adapters/qwen3.py` | `test_qwen3_master.py`、`test_moe_config.py` |
| 同步训练 | 默认执行模式 | `hyper_rl/trainer/sync.py` | `test_trainer_orchestration.py` |
| V4.1 单卡、八卡与双机十六卡 | [运行手册](deepseek-v41-ep.md) 和 [脚本](../scripts/run_deepseek_v41_rl.sh) | [场景与验收](../tests/st/deepseek_v41_rl.py)、[节点内 IPC](../hyper_rl/weight_sync/ipc.py) | [三组 GRPO 用例](../tests/st/test_deepseek_v41_rl.py)、[CPU 检查](../tests/ut/utils/deepseek_v41_rl_checks.py) |
| DeepSeek-V4.1 Flash 八卡训练 EP | [启动脚本](../scripts/run_deepseek_v41_ep.sh) 读取 `DS_EP_CROP`、`RL_ST_DATA` 和 `DS_EP=4` | [减层工具](../tests/st/_deepseek_v41_crop.py) 保留全部专家。[配置生成](../tests/st/deepseek_v41_ep.py) 复用 [V4.1 模板](../examples/gsm8k/configs/deepseek_v41_tiny_gsm8k_8npu.yaml) 和原生 vLLM。 | [系统测试](../tests/st/test_deepseek_v41_ep.py) 用 `compare` 对照 EP1，用 `rl` 跑两步 GRPO。另可显式运行 [CPU 检查](../tests/ut/utils/deepseek_v41_ep_checks.py)。 |
| 分离异步 | `async_training` | `hyper_rl/trainer/fully_async.py`、`hyper_rl/async_runtime/producer.py` | `tests/ut/fully_async/` |
| 共卡异步 | `colocate_async` | `hyper_rl/trainer/colocate_async.py`、`hyper_rl/async_runtime/colocated.py` | `tests/ut/colocate_async/` |
| GRPO/PPO/GSPO | `algorithm.name` | `hyper_rl/algorithm/`、`hyper_rl/workers/actor.py`、`critic.py` | `tests/ut/algorithm/`、`policy/` |
| 概率、目标、bootstrap | `old_log_prob_source`、算法需求 | `hyper_rl/workers/targets.py`、`hyper_rl/data/experience.py` | 目标顺序、概率身份及 PPO 测试 |
| 共享优化器与驻留 | optimizer、accelerator | `hyper_rl/workers/engine/` | optimizer precision、phase offload、checkpoint 测试 |
| 动态 batching / DP balance | 三类 token budget、`balance_dp_tokens` | `hyper_rl/workers/input/` | 分批预算、梯度、行顺序测试 |
| Agent 及真实轨迹 | `agentic`、examples | `hyper_rl/agentic/`、`hyper_rl/data/` | `tests/ut/agentic/`、`data/` |
| native-vLLM | `model_implementation: native` | `hyper_rl/rollout/vllm.py`、`vllm_plugin.py` | rollout runtime、plugin、sampler 测试 |
| full_gather IPC/HCCL | weight_sync、deployment | `hyper_rl/weight_sync/` | transaction、transport、worker 和 MoE 映射测试 |
| RM | `reward_model` | `hyper_rl/reward_model/runtime.py` | `tests/ut/reward_model/` |
| Teacher / OPD / MOPD | `distillation` | `hyper_rl/distillation/`、`hyper_rl/algorithm/distillation.py` | `tests/ut/distillation/` |
| MoE R3 | `train.router_replay.mode` | `hyper_rl/workers/adapters/router_*`、`hyper_rl/rollout/router_capture.py` | router replay 与 MoE 测试 |
| 保存与恢复 | `train.checkpoint` | `hyper_rl/trainer/checkpoint.py`、`hyper_rl/async_runtime/protocol.py` | schema、精度、拓扑、版本、RNG 与 buffer 恢复测试 |

设备测试入口位于 `tests/st/`；使用前按[系统测试说明](../README.zh.md#系统测试)分配设备。
详见[运行时架构](../docs/architecture.zh.md)和[native-vLLM 合同](../docs/vllm_rollout.zh.md)。
