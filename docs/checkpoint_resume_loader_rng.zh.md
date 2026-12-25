# 训练 DataLoader 的 CPU 随机状态隔离设计

## 缺陷与验收范围

DataLoader 创建迭代器消耗训练全局 CPU RNG，属于框架缺陷。单机 DP8、4L8E 同步训练从 Step 2 恢复时，框架已正确恢复 CPU RNG，随后重建迭代器额外抽取一次 base seed。连续路径复用原迭代器。两条路径的样本相同，首次生成前 CPU RNG 和下一输出却不同。旧基线的 56 次迭代器创建均观察到全局状态推进。

本次要求训练数据加载器的构造、迭代器创建、恢复重建和跨 Epoch 重建不消耗全局 CPU RNG。验证使用确定性数据集。用户数据变换自身显式调用随机函数产生的消耗必须保留，不能在外层回写全局 RNG 来掩盖。保留 CPU 和设备 RNG 状态、隔离生成的下一输出、持久化状态和样本顺序的严格比较。

## 统一实现

在 hyper_rl/data/prompts.py 的 `_DistributedPromptSampler` 上为每个加载器创建一个私有 CPU torch.Generator，build_train_dataloader 将同一对象传给 StatefulDataLoader。初始化和每次 set_epoch 时按 (training_seed + epoch) mod 2^64 设置私有种子。保持已有 random.Random(seed + epoch) 洗牌和按逻辑 DP Rank 切片的算法，不引入 Rank 偏移。只在选择 Epoch 时设置私有种子，不在采样器的 `__iter__` 或每个 Batch 上重置。

| 调用点 | Epoch 来源 | 行为 |
| --- | --- | --- |
| 同步首次训练与恢复 | SyncTrainer 在 checkpoints.begin 后取 state.epoch | set_epoch 后创建训练迭代器 |
| 同步跨轮 | SyncTrainer._next_batch 捕获 StopIteration | Epoch 加一，再 set_epoch 和 iter |
| 异步首次及恢复 | StatefulPromptSource 初始化，使用 0 或已存 epoch | set_epoch，按需载入 Loader 状态，再 iter |
| 异步跨轮 | StatefulPromptSource.next_record 捕获 StopIteration | Epoch 加一，再 set_epoch 和 iter |

这些入口已经共用构造函数和 set_epoch。保留调用顺序，避免训练器分别维护随机状态。每个逻辑 Epoch 从相同的私有初始状态创建迭代器，续训时重建当前 Epoch 的迭代器，随后由 torchdata 恢复已消费位置。最后一个 Batch 已交付但未触发 StopIteration 时仍属于当前 Epoch，下一次取批按原有逻辑跨轮。框架在处理 StopIteration 的过程中不提交新的保存点。

## Checkpoint 与兼容性

私有 Generator 仅为加载器提供内部种子，状态由训练 seed 和已保存 Epoch 派生。恢复应使用相同训练 seed、拓扑、数据和采样配置。无需保存长期累积的 Generator 游标，也不向 DCP、异步源状态或完成标记新增必填字段。已有 Checkpoint 继续按旧格式加载，使用恢复的 Epoch 及本次配置的训练 seed 初始化私有生成器。若训练 seed 变化，不能承诺样本或随机序列相同。

旧版本创建迭代器会推进全局状态，新版不会。允许加载旧保存点继续训练，不保证跨版本与旧连续训练逐位相等。使用新提交从头运行 A、C 并生成独立输出目录，B、D 仅加载同一次运行的 A、C 保存点。不能将旧指纹用作新版金标。

多 Worker 使用同一私有随机源隔离主进程。Worker 内部 Torch、Python、NumPy 随机流、随机数据变换、持久 Worker 和预取队列的精确回放属于独立能力，本次 1A 不增加这些硬门槛。保持现有 FP32、Adam、Rollout 检查范围。

## 回归与放行

1. CPU 使用真实 StatefulDataLoader，验证构造和 iter 保持全局状态、私有状态按 Epoch 推进、不同加载器不共享 Generator，并核对原采样顺序。
2. 每轮三批，运行十二步。覆盖第 1、2、3、4、5、8 步及连续多次恢复，比较后续样本、私有状态、全局状态和下一随机输出。注入额外全局抽取，验证检测器能发现偏移。
3. 真实异步源使用小型确定性数据集覆盖首次、恢复和跨轮。用旧式无私有 Generator 的加载器产生状态，验证新路径可加载并保持进度。保留独立 CPU 旧行为负对照。
4. A3 重建四作业。逐 Rank 检查每一对 iter.before 和 iter.after，包含 D 的恢复及跨轮。F 组严格比较 Step 3、4 的 CPU 和设备 RNG 及下一输出。保留探针和所有原有比较。验收区分 RNG 专项与总状态，FP32 覆盖缺口仍可能使总体为 INCONCLUSIVE。CPU 实验不替代 A3 实机回归。
