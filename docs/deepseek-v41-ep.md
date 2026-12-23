# DeepSeek V4.1 在昇腾上跑三步 GRPO 并验证训练 EP

建议按表中顺序运行，前一个任务退出并释放设备后再启动下一个。四个 GRPO 场景各自从初始权重开始，默认跑三步。命令行可用 `--steps 2` 显式跑两步，pytest 入口可用 `DS_RL_STEPS` 覆盖步数。历史任务的 `--summary` 按原始步数复核。TC04 单独做数值对照。双机的两个命令共同启动一次训练。

| 场景 | 权重 | 训练配置 | 本机 vLLM | 核心验收 |
| --- | --- | --- | --- | --- |
| TC01 `single` 单卡 | 已有 Tiny 4L4E | DP1、EP1 | DP1 | 验证单卡采样、奖励、更新与回灌。单卡无法验证跨卡专家通信 |
| TC02 `eight` 单机八卡 | Flash 3L16E | DP8、EP4、EDP 分片 2 | DP8 | 两个四卡专家组，各 rank 负责每层 4 个路由专家 |
| TC03 `dual` 双机各八卡 | Flash 3L16E | DP16、EP16、EDP 分片 1 | 每台 DP8 | 同一专家组横跨两台主机，各 rank 负责每层 1 个路由专家 |
| TC04 `parity` 单机八卡 | Flash 3L16E | DP8、EP1 对 EP8 | 无采样 | 固定输入下的 logits、NLL 和梯度，EP8 每卡每层 2 个专家 |
| TC05 `deep` 单机八卡，可选 | Flash 4L8E | DP8、EP8 | DP8 | 每卡每层 1 个路由专家，连续四层路由和反向传播 |

GRPO 场景训练和推理均用 TP1。EP 复用训练设备。每个 rank 每步取一个问题，每题采样两条回复，使用 GSM8K 真实奖励、参考模型、GRPO 反向传播和优化器。每步用 `full_gather` 发布策略并回读 vLLM 版本。这里验证训练 EP，vLLM 侧 `enable_expert_parallel=false`。默认关闭评估及最终 checkpoint，保留日志、配置和指标。三步只能验收短流程，不能证明收敛或原始全层模型可运行。

## 1. 每台机器准备一次

在已加载 CANN、驱动、PyTorch 和 torch-npu 的 Linux aarch64 容器内执行。使用 Python 3.12。参考[项目安装说明](installation.md)和[已有 A3 配方](../examples/gsm8k/README.zh.md#deepseek-v4-1-parallel)。该配方使用 CANN 9.2.1 与包含 V4.1 实现的 vLLM、vLLM-Ascend 0.30.0。普通同版本镜像也可能缺少 V4.1 解码器。下列安装脚本只装仓库固定的 HyperParallel wheel 和 Hyper-RL 插件，不能补齐底层环境。

~~~bash
git clone -b master https://github.com/llchry/hyper-rl.git
cd hyper-rl
git rev-parse HEAD
npu-smi info
bash docker/install_runtime.sh
python -c 'import torch, torch_npu, hyper_parallel, vllm, vllm_ascend, pyarrow, safetensors, pytest, yaml; print(torch.npu.device_count())'
~~~

以下命令都从仓库根目录运行。先按实际挂载路径修改以下变量，两个节点都要设置。临时目录必须可写并支持符号链接。默认 `compat` 复用已有 V4.1 兼容层，在临时目录生成兼容文件。使用已修复的原生镜像时可以设置 `DEEPSEEK_V41_RUNTIME=native`，双机要保持一致。

~~~bash
export RL_ST_DATA=/data/gsm8k
export RL_ST_RESULT_ROOT=/data/results/v41
export DS_EP_CROP=/models/crops/flash-3l16e
export DEEPSEEK_V41_RUNTIME=compat
unset EP EDP_SHARD ENGRAM_ASSETS DEEPSEEK_V41_HCPRE VLLM_PLUGINS
mkdir -p "$RL_ST_RESULT_ROOT"
python - <<'PY'
import os
import pyarrow.parquet as pq
data = pq.ParquetFile(os.path.join(os.environ["RL_ST_DATA"], "train.parquet"))
print(data.schema_arrow.names, data.metadata.num_rows)
PY
~~~

使用原始 `train.parquet`，保留 `question`、`answer`。若只有历史拼写 `ansower`，脚本自动选择该答案列并记录到 `recipe.yaml`。无需转换成 `prompt`。默认三步时，单卡、八卡和十六卡分别至少需要 3、24、48 行，更多步数按训练总卡数乘步数准备，留足可用且不过长的样本。关闭评估时无需测试集。

## 2. 单卡 Tiny 基线

准备同一策略的两套 Tiny 目录，分别包含训练用扁平配置、vLLM 用嵌套配置以及相应的权重和相同 tokenizer。若 Tiny 需要外部 Engram 资源，请仅在本场景设置 `ENGRAM_ASSETS`。

~~~bash
export TINY_HF=/models/DeepSeek-V41-tiny-4L-4E-hf
export TINY_VLLM=/models/DeepSeek-V41-tiny-4L-4E-vllm
export RL_ST_DEVICES=0
bash scripts/run_deepseek_v41_rl.sh single --run-id tiny01 --check
bash scripts/run_deepseek_v41_rl.sh single --run-id tiny01
bash scripts/run_deepseek_v41_rl.sh single --run-id tiny01 --summary
~~~

`--check` 只校验输入和并行参数，返回 `INPUTS_OK`。只有去掉它才启动训练。每次重跑换一个新 ID，已有的同模式输出目录不会被覆盖。

## 3. 单机八卡 Flash

TC02、TC03 和 TC04 共用一份 3L16E。前两层只有滑窗注意力，Ascend V4.1 的缓存分配还需要第 3 层的长 KV 和索引缓存。旧 2L16E 会触发 `AscendSlidingWindowMLASpec` 缺少 `kv_cache_specs` 的错误，不适用于这三个用例。新目录保留前三层、每层编号 0 到 15 的专家及对应路由权重和偏置。保留隐藏维度、专家宽度、共享专家和原始 top-k，去掉 Engram 表及其投影。脚本借助 HyperParallel 反量化选中的权重，训练和 vLLM 共用同一份导出分片。无需手工切成 8 或 16 份。原模型、输出目录和日志目录要相互独立。已有同格式的裁剪产物时跳过 `prepare`。

~~~bash
unset ENGRAM_ASSETS
export RL_ST_DEVICES=0,1,2,3,4,5,6,7
export SOURCE=/models/DeepSeek-V4.1-Flash
bash scripts/run_deepseek_v41_ep.sh prepare --source "$SOURCE" --profile 3l16e
cat "$DS_EP_CROP/crop.json"
ls "$DS_EP_CROP"/{actor,vllm,crop.json}
bash scripts/run_deepseek_v41_rl.sh eight --run-id flash08-3l --check
bash scripts/run_deepseek_v41_rl.sh eight --run-id flash08-3l
bash scripts/run_deepseek_v41_rl.sh eight --run-id flash08-3l --summary
~~~

默认 `prepare` 使用 `3l16e`。三个精简规格都不能传 `--actor-only` 或 `--engram-assets`。已有 1L384E 的目录需换新路径重新准备。显式 `--layers 1` 仍可用于原有全专家用例。保留原模型目录和符号链接，预检会读取原始配置。裁剪改变了路由候选和模型能力，测试只覆盖裁剪版本。

`crop.json` 的 `weight_bytes` 是单份实际张量字节数。按原始维度估计 3L16E 约 7.2 GB，2L16E 约 5.6 GB，4L8E 约 6.2 GB。导出和启动预检按十进制 8 GB 限制权重。TP1 下每个推理副本仍需完整权重。优化器、激活、KV 缓存及通信缓冲会额外占用内存，权重通过预检不保证训练峰值低于 8 GB。

### 修复已有 3L16E 或 4L8E 的权重同步错误或 EZ0026

若 `finish_weight_update` 报缺少 `mlp.gate.bias_vl`，或 Worker 报 `candidate_topk_blocks` 为 0，请先停掉使用该目录的任务。将 `DS_EP_CROP` 指向旧裁剪目录，确保 `crop.json` 中的原始模型路径可读。跳过 `prepare`，执行以下命令。双机本地副本各修一次，共享目录只需一次。TC05 将 `eight` 改为 `deep`。

~~~bash
bash scripts/run_deepseek_v41_ep.sh repair-rollout
bash scripts/run_deepseek_v41_rl.sh eight --run-id tc02_v6 --check
bash scripts/run_deepseek_v41_rl.sh eight --run-id tc02_v6
bash scripts/run_deepseek_v41_rl.sh eight --run-id tc02_v6 --summary
~~~

`repair-rollout` 只更新 `vllm/config.json`，保留 actor 配置和全部权重。纯文本裁剪没有视觉路由偏置，因此将 `vision_config.num_hidden_layers` 设为 0，避免推理端创建训练端无法发布的 `gate.bias_vl`。保留 `text_config.num_hidden_layers` 和文本路由偏置。确认三步都完成权重发布，再查看汇总。

命令还会将旧的 `candidate_source_layer_id=-1`、`candidate_topk_blocks=0` 恢复为原始 Flash 的值。Ascend 按索引层编号是否大于候选来源层编号决定是否过滤，保留原始边界可以让前几层继续使用无候选过滤模式。该模式仍要求块数在 64 到 2048 之间且为 64 的倍数。

## 4. 双机十六卡 Flash

两台机器使用相同提交、运行时、原始权重、裁剪产物和训练文件。建议通过共享挂载让两机能访问相同绝对路径，包括 `crop.json` 中的源目录。非共享环境必须保留软链接目标，确认两机权重内容一致。脚本比对数据、tokenizer、模型配置和权重索引摘要，未逐个哈希大型权重分片。

两机主机名要不同，各自可见本机 8 张卡，确认 HCCL 网络互通。把示例地址换成节点 0 在训练网络中的可达 IP。两机均执行以下公共设置。需要指定通信网卡时，在各机按实际路由配置，勿将跨机网卡固定在 `lo`。训练使用 HCCL 端口范围 62000–62099，vLLM 使用 62600–62799。各机的 vLLM 只监听本机回环地址，使用相同端口，默认 18501。确保 rendezvous 端口 29591 可达且未被占用。

~~~bash
unset ENGRAM_ASSETS GLOO_SOCKET_IFNAME
export RL_ST_DEVICES=0,1,2,3,4,5,6,7
export MASTER_IP=192.0.2.10
export JOB=flash16-3l
hostname
git rev-parse HEAD
npu-smi info
~~~

节点 0 执行以下命令。预检完成后启动训练，等待另一个节点加入。

~~~bash
args=(dual --node-rank 0 --master-addr "$MASTER_IP" --master-port 29591 --run-id "$JOB")
bash scripts/run_deepseek_v41_rl.sh "${args[@]}" --check
bash scripts/run_deepseek_v41_rl.sh "${args[@]}"
~~~

节点 1 在另一终端用相同的任务 ID 和地址启动。两台机器的训练命令需要同时运行。

~~~bash
args=(dual --node-rank 1 --master-addr "$MASTER_IP" --master-port 29591 --run-id "$JOB")
bash scripts/run_deepseek_v41_rl.sh "${args[@]}" --check
bash scripts/run_deepseek_v41_rl.sh "${args[@]}"
~~~

等待两端都返回。共享结果目录时直接在节点 0 汇总。若各机写入本地磁盘，先把节点 1 的整个 `run-node1` 目录复制到节点 0 同一任务目录。下面的 `scp` 仅用于非共享目录并假设两端路径相同，替换主机名和登录账号。

~~~bash
# scp -r "user@node1:$RL_ST_RESULT_ROOT/dual/$JOB/run-node1" "$RL_ST_RESULT_ROOT/dual/$JOB/"
bash scripts/run_deepseek_v41_rl.sh dual --run-id "$JOB" --summary
cat "$RL_ST_RESULT_ROOT/dual/$JOB/summary.json"
~~~

## 5. 查日志、判定和归档

所有场景都使用 `$RL_ST_RESULT_ROOT/<场景>/<任务ID>/`。启动时打印 `DS_RL_RESULT`。日志按节点拆分，预检写入 `check-nodeN`，训练写入 `run-nodeN`。训练超时默认 7200 秒，可加 `--timeout 10800`。只改 vLLM 端口用 `--port`。

| 文件 | 观察内容 |
| --- | --- |
| `contract.json`、`recipe.yaml`、`command.json` | 输入摘要、实际列名、并行度、训练和启动参数。命令中临时路径会被回收，重跑使用入口脚本 |
| `npu-smi.log`、`phase-1.log`、`torchrun/**/{stdout,stderr}.log` | 启动前设备快照、启动器日志、各 rank 输出和本地 vLLM 日志 |
| `rank-*-step-*.json`、`step-1.json`、`step-2.json`、`step-3.json` | 本地及全局 rank 的主机名、EP 组、每层专家数、路由行数、反传次数、采样与发布版本 |
| `rank-*.json`、`training.json` | 各 rank 正常结束标记和全局 rank 0 的逐步指标 |
| `result.json`、`failure.log` | 节点退出状态、提交号、软件版本、起止时间，以及异常时的堆栈 |
| `summary.json` | 在任务目录运行 `--summary` 验收通过后生成。双机必须两个节点均通过且全局报告一致 |

以双机为例，训练时可从另一终端观察。归档前先等两端都退出并收齐目录。

~~~bash
D="$RL_ST_RESULT_ROOT/dual/$JOB"
find "$D" -type f -name '*.log'
grep -rEn --include='*.log' 'DS_EP_INIT|DS_RL_STEP|DS_RL_DONE|Traceback|out of memory|HCCL' "$D" | tail -80
cat "$D/run-node0/training.json"
tar -C "$RL_ST_RESULT_ROOT/dual" -czf "$RL_ST_RESULT_ROOT/$JOB.tar.gz" "$JOB"
~~~

- 每步都需有生成 token、有效训练 token、优化器更新、正学习率、有限指标和有效的采样概率差异统计。权重桶数、确认数、释放数应一致。三步 `sampled_version → served_version` 应依次为 `0 → 1`、`1 → 2`、`2 → 3`。
- EP4、EP8 和 EP16 逐步验收每组每层的路由与专家反传。双机还要看到 `cross_node_ep=true`、两台主机和每卡每层 1 个本地路由专家。EP1 的 `training_ep=false` 是预期结果。
- `PASS` 表示训练闭环通过。另看 `train/gradient_norm`、`reward/mean`、`reward/std` 和 `reward/zero_std_groups`。同题两条回复同分可能导致优势全零。若需要把至少一步正梯度作为硬条件，给训练命令和汇总命令加 `--strict-grad`。双机两端要一致。梯度全零时可多跑几步检查奖励分布。
- 失败时先看 `failure.log` 和最先报错的 rank 的 `stderr.log`。双机卡在启动阶段时检查节点 0 地址、两个节点的 rank、网卡、端口和 HCCL。显存不足时检查是否保留了多余层、旧进程及 vLLM 副本。强制中断后可能仍显示 `RUNNING`，不能计为通过。

## 6. 如何确认训练 EP 参与计算

在 `eight` 和 `dual` 的每一步检查 `step-N.json`。以下命令打印各 rank 的本地权重形状、各层反向次数，以及实际发往其他卡的浮点行数。双机还会单独打印跨主机行数。

~~~bash
python - "$RL_ST_RESULT_ROOT/eight/flash08-3l/run-node0" <<'PY'
import json, pathlib, sys
for path in sorted(pathlib.Path(sys.argv[1]).glob("step-*.json")):
    ranks = json.loads(path.read_text())["ranks"]
    for r in ranks:
        print(path.name, r["rank"], r["group"], r["layers"])
        for phase, t in r["traffic"].items():
            pairs = list(zip(r["group"], t["sent"]))
            print(phase, t["calls"], t.get("paths"), "remote", sum(n for p, n in pairs if p != r["rank"]),
                  "cross-host", sum(n for p, n in pairs if ranks[p]["host"] != r["host"]))
PY
~~~

逐层观察专家实际调用时 `gate_up_proj`、`down_proj` 本地张量的首维，并核对路由、专家输出的反向钩子。测试进程观测 HyperParallel 的 `Uneven` 和 `Padded` 两种 eager All-to-All 实现。前向、反向各在对应函数成功返回后计数，排除整数元数据和填充行。激活重算归入前向。每组逐对核对发送与接收行数，每步两个方向都必须发生非本卡传输，双机还要求跨主机传输。行数不能用来估算网络带宽。

若验收报 `No forward EP exchange`，保留旧结果，更新脚本后用新的 `--run-id` 重新跑三步。单独执行 `--summary` 无法补采数据。检查 `DS_EP_PROBE`、`DS_EP_INIT` 和 `DS_RL_STEP`，以及每步的 `ep_backend`、`traffic.forward.paths` 和 `traffic.backward.paths`。路径记录进程组后端和实际命中的实现。若仍无记录，需结合 `result.json` 中的版本及实际通信实现排查，不能判为通过。

## 7. 同一份 Flash 做 EP1 与 EP8 数值对照

这是额外的单机八卡计算正确性检查。复用 TC02 的 3L16E 和原始数据。若尚未准备，请先设置下面的目录并执行 `bash scripts/run_deepseek_v41_ep.sh prepare --source "$SOURCE" --profile 3l16e`。两个进程组依次在同一台八卡设备上跑，保持 DP8、TP1、种子、样本顺序和初始权重不变，仅改变专家并行度。不要用单卡 Tiny 的结果做参照。安排独立的可写结果空间。EP1 会保留 FP32 梯度和 logits 二进制，梯度文件约占有梯度参数总数乘 4 字节，建议 3L16E 为对照结果额外预留 40 GB。每次还原一个完整参数梯度，峰值显存可能高于训练。目录中包含敏感的模型衍生数据，请控制访问范围。

~~~bash
unset ENGRAM_ASSETS
export RL_ST_DEVICES=0,1,2,3,4,5,6,7
export RL_ST_TIMEOUT=10800
export DS_EP_CROP=/models/crops/flash-3l16e
bash scripts/run_deepseek_v41_ep.sh parity
~~~

TC04 的 `ep8/rank*.json` 按层区分首次前向和激活重算。`calls`、`rows` 只统计反向前的专家调用和路由行数。每层首次前向的组内行数必须等于组内输入 token 总数乘 TopK。`recompute_calls`、`recompute_rows` 单独记录反向期间重放的专家调用。通信统计仍覆盖整个计算过程。若旧报告只有累计行数，请重新执行 `parity`，不要将累计值直接除以 2。

反向完成后先调用 `hsdp_sync_stream()`，按 HyperParallel 的顺序优先读取 FP32 `main_grad`，没有时读取 `grad`。每侧的 `gradient_sources.json` 记录各参数的来源，`phase-1.log` 中查找 `DS_EP_GRADS` 查看数量。若旧报告的 `gradients.json` 为空，需要重新运行两组计算。

从终端打印的 `DS_EP_RESULT` 找到 `v41-parity-ep8-*` 目录。每 rank 一条固定 prompt，核对 token ID 和 attention mask 的 SHA256。在 eval 模式开启自动求导，不采样、不更新参数。使用同一串 token 作为下一词标签，对每个 rank 的平均负对数似然 NLL 做反传。这里验证模型计算一致性，GRPO 奖励与策略更新另由前三个场景验证。

| 结果 | 默认验收阈值 |
| --- | --- |
| `ep1/rank*.json`、`ep8/rank*.json` | 全词表 logits 各 rank 相对 L2 误差 ≤ 0.01，平均 NLL 绝对差 ≤ 0.01 |
| `comparison.json` | 所有有效位置的目标 token log-prob 最大绝对差 ≤ 0.05 |
| `ep*/parameters.json`、`ep*/gradients.json` | 核对参数名、全局形状和梯度有无。按全局顺序还原所有非空梯度，逐参数相对 L2 误差 ≤ 0.05 或最大绝对差 ≤ 1e-5，且两侧必须存在非零路由专家梯度 |
| `parity.json` | 最终 `passed`、最大偏差和超限参数名。提前中断时查看每侧 `phase-1.log`，只有前向对照通过不足以判定成功 |

相对 L2 以 EP1 为基准。阈值是本用例建议的初始筛查值，尚未在目标设备上标定。若超限，先检查输入哈希、每层路由、首个超限的梯度张量，再用相同设置重复 EP1 评估运行间波动。

### TC04 数值偏差定位

已完成两组计算的 3L16E 结果可以离线重新汇总，无需 NPU 或原始权重。将 `D` 设为终端打印的 `DS_EP_RESULT` 目录。命令重新检查原始 rank 与梯度报告，更新 `comparison.json` 和 `parity.json`。数值超限仍返回非零退出码，请在失败后继续查看报告。

~~~bash
bash scripts/run_deepseek_v41_ep.sh parity-report "$D"
cat "$D/parity.json"
~~~

`forward.over_atol` 为绝对误差大于 0.05 的预测位置数。`forward.ranks` 按 rank 给出最大误差及从 0 开始的预测位置 `worst_index`。每个位置预测下一枚 token。先看 `max_nll_delta`、`max_logit_relative_l2` 和 `failed_gradients`。即使 log-probability 超限，这些指标也会写入报告。

新运行的 `ranks[].moe` 按层比较 MoE 输入、路由器原始 logits（`scores`）、按专家编号排序的路由权重以及 MoE 输出。`changed_tokens` 为 TopK 专家集合变化的 token 数，`first_changed` 为首个变化的输入位置。若集合发生变化，权重向量的差异也可能包含不同专家的贡献。旧运行缺少逐层记录，显示为 `null`。定位时寻找最早出现差异的阶段，逐层指标仅用于诊断。EP1 的参考激活与梯度一样需要限制访问。

### TC04-A 至 E 对照实验

沿用第 7 节的 3L16E、原始数据和八卡环境。所有对照均为单机八卡，前向、反向均执行，不启动 vLLM、不更新参数。每对使用独立进程组，同一 rank 的输入哈希必须相同。测试进程退出后不保留框架改动。依赖仓库锁定的 HyperParallel 实现。

| 命令参数 | 两次计算 | 要回答的问题 |
| --- | --- | --- |
| `parity` 或 `parity-a` | EP1 → EP8 | 正式验收，保持原生路由、算子和阈值 |
| `parity-b1` | EP1 → EP1 | 不切专家时的重复运行误差 |
| `parity-b8` | EP8 → EP8 | 含实际 EP 通信的重复运行误差 |
| `parity-c` | EP1 → EP8 | EP8 回放每层每个 token 的 EP1 专家 ID，用 EP8 当前分数重新计算归一化权重，保留梯度；验证专家集合不变 |
| `parity-d` | EP1 → EP8 | EP8 通过 HP 开关禁用融合 Permute/Unpermute，保留原生通用路径的权重转换与聚合 |
| `parity-e` | EP1 → EP8 | 两侧按全局专家编号，用 FP32 乘路由权重并累加，最后转回专家输出精度 |

单独跑某一对时将下方参数换成对应名称。`parity-b` 连续跑 B1、B8。`parity-all` 顺序跑六对，共 12 次八卡启动。按每对预留约 40 GB 磁盘空间估算，全套建议预留约 240 GB。空间紧张时分组跑并归档。E 会为 EP1 的每个 token 展开 TopK 个槽位，用原专家模块逐槽计算单位权重输出，内存峰值可能升高。EP8 复用 HP 的派发、专家计算和 All-to-All，通过逆排列恢复原槽位后聚合。E 会改变聚合顺序和实现，不能单凭误差下降断言某个算子有缺陷。

~~~bash
export DS_EP_CROP=/models/crops/flash-3l16e
export RL_ST_DATA=/data/gsm8k
export RL_ST_DEVICES=0,1,2,3,4,5,6,7
export RL_ST_TIMEOUT=10800
export RL_ST_RESULT_ROOT=/data/results/v41
unset ENGRAM_ASSETS
mkdir -p "$RL_ST_RESULT_ROOT"
df -h "$RL_ST_RESULT_ROOT"
bash scripts/run_deepseek_v41_ep.sh parity-all
~~~

按终端 `DS_EP_RESULT` 找到目录。根目录 `summary.json` 每完成一对就更新。全套的 `a/`、`b1/`、`b8/`、`c/`、`d/`、`e/` 各有 `parity.json` 和 `comparison.json`。单对运行直接写入结果根目录。B 的第二次结果在 `repeat/`，其余第二次在 `ep8/`。离线汇总时传单对目录，如 `bash scripts/run_deepseek_v41_ep.sh parity-report "$D/c"`。

数值超限会继续运行下一对，最后统一返回失败。若是启动、输入、通信、路由或梯度覆盖异常，立即停止，先检查对应的 `phase-1.log`。对照各组 `max_logprob`、`over_atol`、`max_logit_relative_l2`、`max_nll_delta` 和 `failed_gradients` 数量。逐层看 `ranks[].moe`，核对 `rank*.json` 中的 `parity_case`、`forward_diagnostic_calls` 和 `diagnostic_calls`。后者包含激活重算。B 至 E 仅用于定位，即使全部通过也不能替代 A 的正式结论。

### 7.1 TC04-F 至 I 追加定位

在同一个 3L16E 环境下沿用上文的权重、数据、八张卡和超时配置。只跑新增四对时执行以下命令，每对各启动一次 EP1 和 EP8。每对仍建议预留约 40 GB 磁盘，四对约 160 GB，另为 G 的逐专家激活留出余量。原有 parity-all 仍只运行 A 至 E。

~~~bash
bash scripts/run_deepseek_v41_ep.sh parity-extra
~~~

也可以把最后的参数换成下表中的单组参数。每对都执行模型前向、平均 NLL 和反向梯度比较，无优化器更新。阈值与 A 一致。

| 参数 | 控制变量 | 重点检查 |
| --- | --- | --- |
| `parity-f` | 组合 C 的路由回放与 E 的 FP32 有序聚合 | EP8 初始前向的 forward_replays 和 forward_diagnostic_calls 均为 3。三个层的 changed_tokens 均为 0 |
| `parity-g` | 观察原始 eager 专家投影。只对齐同一源 rank、token、全局专家编号的行 | 查看 ranks[].expert_trace 的 matched、unmatched、changed_margins 和 experts。先看第 0 层 |
| `parity-h` | 两侧使用 HyperParallel 同一 eager SwiGLU 实现和 E 的有序聚合，保留自然路由与不同的本地行数 | 对比 E 与 H。EP8 的 forward_aligned 为 3。要求正的 swiglu_limit |
| `parity-i` | 使用 EP8 三层实际路由单独发送源 rank、槽位和专家标记，逐元素核对返回值与非均匀反向梯度 | transport_passed 单列。ranks[].transport 的 checks 覆盖排列、来源、专家归属、返回值和梯度 |

G 在首次前向截取实际 linear 输入输出。要求 HF 和 HP 均使用非分组、每个专家两次 linear 的打包 Gate/Up 实现，路径不匹配时停止。EP8 在梯度采集后把各阶段结果传回源 rank。专家的 stages 依次为 input、gate_up、activation、down、weighted。weighted 由截取的 down 输出与路由权重按 FP32 重建，用于对照。routed、shared、merged 是实际分支和合并输出。first_difference 表示第一个非零差异，不能单凭它认定算子有误。changed_margins 是发生专家切换的位置及两侧第六、第七名经偏置修正后的得分间隔。

I 的标记使用独立的可求导通信，验证 dispatch 排列和逆排列，在目标端按专家编号缩放。它不验证融合 unpermute 的加权运算。G、I 的辅助交换均排除在模型通信计数之外。即使 I 的 transport_passed 为 true，原始数值超限仍会令该组 passed 为 false。F 至 I 均不能替代 A。

组跑后将 D 设为终端打印的 DS_EP_RESULT 目录，收集五份报告。数值超限会保留结果并继续，最后返回非零退出码。若启动或结构校验失败，检查对应的 phase-1.log。单跑时直接查看结果根目录中的 parity.json。

~~~bash
cat "$D/summary.json"
tar -C "$D" -czf tc04-extra.tar.gz summary.json f/parity.json g/parity.json h/parity.json i/parity.json
~~~

## 8. TC05 可选的单机八卡四层训练

在原始 Flash 上另导出前四层，每层选前 8 个路由专家。子 shell 内临时修改路径，退出后仍使用进入子 shell 前的路径。已准备好 4L8E 时跳过 prepare。

~~~bash
(
  set -e
  unset ENGRAM_ASSETS
  export RL_ST_DEVICES=0,1,2,3,4,5,6,7
  export DS_EP_CROP=/models/crops/flash-4l8e
  bash scripts/run_deepseek_v41_ep.sh prepare --source "$SOURCE" --profile 4l8e
  bash scripts/run_deepseek_v41_rl.sh deep --run-id deep08 --check
  bash scripts/run_deepseek_v41_rl.sh deep --run-id deep08
  bash scripts/run_deepseek_v41_rl.sh deep --run-id deep08 --summary
)
~~~

查看 `$RL_ST_RESULT_ROOT/deep/deep08/` 下每一步的四层专家形状、反向计数和通信量。4L8E 不能用于双机 EP16。

## 9. 代码和复查入口

[启动脚本](../scripts/run_deepseek_v41_rl.sh) 调用[场景配置与验收](../tests/st/deepseek_v41_rl.py)。[分布式 worker](../tests/st/_deepseek_v41_rl_worker.py) 复用同步训练器。[四个 GRPO 用例](../tests/st/test_deepseek_v41_rl.py) 也可通过 `DS_RL_CASE=single|eight|dual|deep` 选定后用 pytest 启动。双机 pytest 额外设置 `DS_RL_NODE_RANK`、`DS_RL_MASTER_ADDR` 和 `DS_RL_RUN_ID`。脚本和 pytest 是同一组测试的两个入口，只用一个即可。

~~~bash
python -m pytest -q tests/ut/utils/deepseek_v41_rl_checks.py tests/ut/utils/deepseek_v41_ep_checks.py \
  tests/ut/weight_sync/test_node_rollout.py tests/ut/trainer/test_deepseek_v41_parallel.py
~~~

以上单元测试只验证配置、通信控制逻辑和结果判定。目标机的实际 HCCL、采样、反向传播和权重同步以实际运行目录为准。
