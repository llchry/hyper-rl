# MN-001 · 昇腾 A3 双机 16 卡 Checkpoint 保存与加载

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
