# 昇腾 A3 双机 16 卡 Checkpoint 保存与加载

第 1～4 节为 MN-001 基础用例，第 5 节为 MN-002～006 扩展用例。
所有用例沿用同一个双机入口。默认不传 `--case` 时只运行 MN-001。

## 1. 验证范围

测试使用生产代码 `RLCheckpointManager`、HyperParallel DCP、HCCL 和 Schema 3。
两个 Linux 主机各运行 8 个进程，组成 16 个 Rank。每个 Rank 持有同一逻辑权重的不同分片。
使用小型 FP32 线性层、Adam、StepLR 和 96 个合成样本。无需模型目录、外部数据、vLLM 或 Ray。
本用例验证双机存储、加载和恢复后首次更新，不覆盖 DeepSeek 4L8E 完整 GRPO、策略发布、EP 或跨卡数恢复。

| 阶段 | 行为 | 验收 |
| --- | --- | --- |
| 保存 | 两次更新后保存 step_2，原进程继续执行第 3 步 | 16 份不同权重分片，16 份 Rank 状态，完成标记和连续训练结果 |
| 重启 | 两台机器第一批进程全部退出后，换端口启动 16 个新进程 | 新初始权重及 CPU/NPU 随机状态须与保存时不同 |
| 加载 | 16 个 Rank 校验共享断点、加载模型与运行状态 | 第 2 步权重、Adam、调度器、学习率、进度、DataLoader、CPU/NPU RNG 严格一致 |
| 续训 | 读取第 3 步样本，执行跨机求和与一次真实梯度更新 | 样本、随机输出、全局求和、更新后的权重与优化器等必须与连续路径一致 |

## 2. 两台机器均执行

使用相同版本的 A3 训练镜像、已安装官方 HyperParallel wheel 的 Python 环境和已验证可用的双机 HCCL 网络。
每机独占 8 卡。主机网络和设备网络均须互通，节点 0 的 TCP 29751、29752 可被节点 1 访问且未被占用。
两边需要以相同绝对路径挂载同一份可读写存储，例如 NFS。不能在两机分别创建互不相通的本地目录。

已有仓库在各自根目录执行以下命令。新机器可先执行
`git clone -b test/checkpoint-resume https://github.com/llchry/hyper-rl.git` 并进入仓库。

```bash
git switch test/checkpoint-resume
git pull --ff-only
git rev-parse HEAD
npu-smi info
ip -br addr
export HYPER_PARALLEL_PLATFORM=torch
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python -c 'import torch, torch_npu, hyper_parallel, torchdata; print(torch.__version__, torch.npu.device_count())'
python -m pytest -q tests/ut/utils/test_checkpoint_two_node.py tests/ut/utils/test_checkpoint_transactions.py
```

按现场环境替换下列示例值。两台机器使用相同的节点 0 地址、共享目录和本轮编号。
网卡名按各自主机填写，沿用现有双机训练的 HCCL 配置。不要用回环地址。

```bash
export MN_MASTER=192.168.10.11
export MN_ROOT=/mnt/shared/hyper-rl-checkpoints
export MN_RUN=a3-001
export HCCL_SOCKET_IFNAME=bond0
export GLOO_SOCKET_IFNAME=bond0
export OMP_NUM_THREADS=1
mkdir -p "$MN_ROOT"
df -h "$MN_ROOT"
```

## 3. 每个节点启动一次

在两个终端中执行，启动顺序不限。每个阶段默认最多等待 900 秒。
脚本会核对两台主机的启动标识、提交、参数、共享文件双向可见性，并协调两轮 torchrun。
同一轮只需在每台机器各运行一次命令，保存结束后自动重启加载。重复测试请两边同时换一个新的 MN_RUN。

**节点 0** 使用 MN_MASTER 所在的机器。

```bash
python -m tests.st.checkpoint_two_node --node-rank 0 \
  --master-addr "$MN_MASTER" --root "$MN_ROOT" --run-id "$MN_RUN"
```

**节点 1** 使用另一台机器。

```bash
python -m tests.st.checkpoint_two_node --node-rank 1 \
  --master-addr "$MN_MASTER" --root "$MN_ROOT" --run-id "$MN_RUN"
```

## 4. 结果和排查

预期两个终端均打印 PASS 并返回 0。节点 0 汇总结果。首次运行保留原断点直到复核完成。

```bash
run="$MN_ROOT/mn-001-$MN_RUN"
cat "$run/report.md"
python -m json.tool "$run/result.json"
ls "$run/save/checkpoints/step_2"
tar -C "$MN_ROOT" --exclude=checkpoints -czf "mn-001-$MN_RUN-logs.tar.gz" "mn-001-$MN_RUN"
```

- 启动阶段等待对端时，检查两机的目录是否共享、编号是否相同、访问权限是否正确。
- 保存或加载失败时，检查 node0 和 node1 下对应的 save.log、restore.log 和 failed.json。任一节点失败会通知对端停止本轮子进程，失联时由超时机制终止。
- 若在生成汇总前失败，可能没有 report.md。缺少 Rank 证据不能计为通过。
- 结果中的 boundary 表示刚恢复时的状态，next 表示第 3 步输入，final 表示第 3 步更新后的状态。保存与恢复目录各有 16 份 Rank JSON。
- 默认端口冲突时两边均指定 `--port 29851`，同时预留 29852。需要延长等待时两边均指定 `--timeout 1800`。

## 5. 双机扩展用例

两台机器先完成第 2 节，保持原有 MN_MASTER、MN_ROOT、HCCL 网络及设备配置。
新增用例推荐按 5、6、4、2、3 的顺序运行，先检查基础恢复，再投入真实模型。
每次只启动一个用例。每个阶段分配一个连续的主端口，默认从 29751 开始，三阶段用例还需空闲的 29753。

| 用例 | 参数 | 训练对象 | 关键验收 |
| --- | --- | --- | --- |
| MN-002 | --case 2 | DS V4.1 Flash 4L8E，同步 GRPO，DP16、EP1 | C 提交第 2 步后正常退出，D 恢复并执行第 3、4 步 |
| MN-003 | --case 3 | 同一模型，DP16、EP8、EDP 分片为 2 | 额外核对实际专家并行规模、每个 EP 位置出现两次、恢复前后 Rank 映射和专家权重证据 |
| MN-004 | --case 4 | MN-001 分片模型 | 保留第 2 步，在第 3 步保存期间终止节点 1 训练进程组；拒载残缺目录并显式回退到第 2 步 |
| MN-005 | --case 5 | MN-001 分片模型 | 第 1 步、第 2 步连续两次重启，首步恢复、第二次提交与第 3 步更新均和连续路径比较 |
| MN-006 | --case 6 | MN-001 分片模型 | 16 卡保存，节点 0 用实际 8 卡进程组预检并拒绝，节点 1 等待汇总 |

### 5.1 两机启动方法

两台机器分别进入同一版本的仓库。节点 0 设置 `export MN_NODE=0`，节点 1 设置 `export MN_NODE=1`。
先在两边使用以下命令运行 MN-005，后续两边同步更改 CASE 和 MN_RUN。相同编号重复执行须更换 MN_RUN。

```bash
export CASE=5
export MN_RUN=a3-round01
python -m tests.st.checkpoint_two_node --node-rank "$MN_NODE" \
  --master-addr "$MN_MASTER" --root "$MN_ROOT" --run-id "$MN_RUN" \
  --case "$CASE" --timeout 1800
```

- MN-005 的 save 阶段连续计算 3 步，middle 加载 save 的第 1 步并生成新的第 2 步，restore 加载 middle 的第 2 步。
- MN-006 预期所有 8 个 Rank 都收到 checkpoint=16、active=8 的明确拒载原因。其他报错不可替代，不测试自动重分片。
- MN-004 仅在独占的测试作业上执行。crash 阶段中 Rank 8 暂停在本地运行状态写入前，其余 15 个 Rank 写完后同步等待。
  节点 1 的监督器先终止自己的训练进程树，节点 0 随后清理本地作业。两台监督器必须保持运行。
  这是节点训练进程组故障模拟，不包括服务器断电、网络中断或自动发现断点。预期 crash 阶段有 -9，其余阶段正常退出。

### 5.2 MN-002、MN-003 的额外准备

仅这两项需要真实权重和数据。先按[单机指导](checkpoint_resume_4l8e.zh.md)确认两台机器上均可使用同一份 4L8E Actor 和 vLLM 导出。
必须使用明确声明 validation_crop 的训练配置。两机启动时比较模型配置摘要和两个 Parquet 文件摘要，不校验原始模型分片逐字节相同。
以下路径沿用此前的 A3 测试示例，按实际挂载位置调整。

```bash
export RL_ST_MODEL=/home/rl/sourceModels/DeepSeek-V4.1-Flash-1017-4l8e/actor
export VLLM_MODEL=/home/rl/sourceModels/DeepSeek-V4.1-Flash-1017-4l8e/vllm
export RL_ST_DATA=/home/rl/datasets/gsm8k-6400-500
export DEEPSEEK_V41_RUNTIME=compat
export CASE=2
export MN_RUN=grpo-round01
python -m tests.st.checkpoint_two_node --node-rank "$MN_NODE" \
  --master-addr "$MN_MASTER" --root "$MN_ROOT" --run-id "$MN_RUN" \
  --case "$CASE" --timeout 5400
```

MN-002 通过后，两边将 CASE 改为 3、MN_RUN 改为 ep8-round01 再启动。
每个用例至少预留两份完整模型和优化器断点的容量。两台机器的仓库和模型路径需可在各自运行环境解析，结果目录必须共享。

训练端为双机 16 卡。推理服务在节点 0 使用本机 8 卡，节点 1 通过框架 TCP 中继访问，推理 DP8。
本用例复用多机运行时补丁和 TCP 代理，无需 Ray。两机 127.0.0.1 的 18500 须空闲。
节点 0 的 MN_MASTER 地址上会监听 18501，端口转发至 vLLM 服务。仅在隔离的训练网络中运行，限制该端口只允许节点 1 访问，不对公网开放。
训练 HCCL 使用 60000～61999、64600～64799，推理服务另用 62000～63999。避免与其他任务共用这些端口。

每阶段训练上限保持 4 步。抽取 96 条数据，每个 DP 位置每步 2 条，每个 Epoch 3 步。
C 保存前受控推进 CPU 和设备 RNG。D 检查保存、解码和生效后的状态、FP32 布局、首轮权重发布、实际样本、跨 Epoch、学习率及 Adam 推进。
本组验证恢复功能，不以真实随机生成序列或最终训练权重逐位相同作为验收条件。

### 5.3 查看与打包扩展结果

```bash
name=$(printf 'mn-%03d-%s' "$CASE" "$MN_RUN")
run="$MN_ROOT/$name"
cat "$run/report.md"
python -m json.tool "$run/result.json"
tar -C "$MN_ROOT" --exclude=checkpoints --exclude='*-runtime' \
  --exclude=torch_extensions --exclude=wandb -czf "$name-logs.tar.gz" "$name"
```

出现错误时查看 node0、node1 下对应阶段日志和 failed.json。GRPO 还需查看 C、D 下的 vllm_server.log 及每个 Rank 的 JSON。
若第一阶段就失败，后续目录或报告可能未生成。请保留两个节点的首个错误及启动终端输出。
