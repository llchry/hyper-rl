# 昇腾 A3 单机 8 卡 · DeepSeek V4.1 Flash 4L8E 断点续训实操

**目标**　在 A3（910C）上使用已有的 4 层、8 路由专家减层权重，验证同步 GRPO 的同源分叉恢复及正常停止后重启。[启动脚本](../tests/st/run_a3_4l8e_resume.sh) 和[续训测试入口](../tests/st/checkpoint_resume.py) 随仓库一起提供。

**先确认两个容易混淆的点。** 4L8E 的 8 表示模型中配置的路由专家数。当前续训入口使用 DP8、TP1、EP1、EDP1、CP1，推理 DP8、TP1、PCP1。设置 EP=8 不会把此入口变成 EP8 测试。已有 V4.1 示例的 4L4E 和 8L8E 结果不能当作 4L8E 的实测结果。

文中的通过值均为预期，实际结论以本次运行的报告为准。请按顺序执行，任一阶段失败先定位，保留日志。

### 换用 A5 镜像时

沿用下文 8 卡入口，先执行 `check`、`preflight`、`resume`。记录实际设备、torch-npu、HyperParallel、
vLLM 和 vLLM-Ascend 版本，并在新结果目录重建基线。A3 的实测结果不代表 A5 已通过。

- `compat` 仅对可识别的旧版关闭顺序及重载日志应用对应补丁。`Keeping image` 或
  `Keeping original` 表示该处沿用镜像实现。仍须检查进程是否正常退出、权重发布和恢复结果。
  若镜像已原生支持该模型和所需算子，可单独验证 `DEEPSEEK_V41_RUNTIME=native`。
- 使用 A5 融合稀疏 MLA 反向路径时，确认 HyperParallel 支持 A5 反向调度，且对应的
  `cann_ops_transformer` 提供 `sparse_flash_mla_grad_metadata`。导入检查不覆盖真实反向计算。
- 双机 MN-002、003 使用同一运行时准备逻辑。两机使用相同镜像和运行模式，逐机确认可见设备。
  MN-001、004、005、006 不启动 vLLM。

双机 16 卡分片保存与加载的独立用例见 [MN-001 双机测试指南](checkpoint_two_node.zh.md)。

## 1. 进入已有 A3 训练环境

推荐在已经能够运行 DeepSeek V4.1 的训练容器内执行，选择 host 模式，即在当前环境直接启动。不要在里面再次创建 Docker 容器。确认已挂载模型、GSM8K、可写输出盘和代码仓库。

使用 Bash，建议在 tmux 会话内操作，下面各节在同一个终端执行。

### 1.1 获取测试分支并记录版本

若已有干净的测试仓库，直接进入根目录后执行 1.2。否则新建独立目录，避免影响已有 EP 分支或覆盖旧实验。

```bash
git clone --single-branch --branch test/checkpoint-resume \
  https://github.com/llchry/hyper-rl.git hyper-rl-4l8e
cd hyper-rl-4l8e
bash tests/st/run_a3_4l8e_resume.sh --help
```

后续更新时，在上述克隆目录内确认当前分支为 test/checkpoint-resume 且工作区干净，然后执行以下命令。既有实验需要复现时，保留原提交号并在单独目录检出该版本。一次实验期间不要切换版本。

```bash
git status -sb
git pull --ff-only
git rev-parse HEAD
```

离线服务器可从联网机器拷贝上面的整个新目录，包括 .git 和 .artifacts。单独复制 tests 目录可能丢失版本和运行时资源。不要套用旧的 79e991e 压缩包。

### 1.2 核查代码和运行环境

```bash
pwd
git log -1 --oneline
git status --short
ls -l tests/st/checkpoint_resume.py tests/st/_resume_probe.py \
  examples/gsm8k/scripts/run_deepseek_v41_parallel.sh
python -V
npu-smi info
df -h /dev/shm
free -h
```

记录 git log 显示的提交号，核对四阶段日志及 result.json 中的 commit。使用项目已验证的 Python 3.12、CANN、torch_npu、HyperParallel wheel、vLLM 和 vLLM-Ascend。检查 8 个训练设备可见且空闲。若手动进入容器后无法导入 acl，按镜像路径先加载 CANN，例如执行 `source /usr/local/Ascend/cann/set_env.sh`，或使用该镜像对应的 ascend-toolkit/set_env.sh。不要覆盖原有 CANN 的 PYTHONPATH。

## 2. 确认模型目录并配置变量

### 2.1 只有一个模型目录怎么办

先在模型挂载点下找出实际包含 config.json、tokenizer.json 和 safetensors 的目录。路径按机器修改。

```bash
find /models -maxdepth 4 -name config.json -print
```

| 现有文件 | 如何指定 |
| --- | --- |
| 同一导出下有 actor/ 或 hf/ 和 vllm/ 两个子目录 | RL_ST_MODEL 指向 actor 或 hf，VLLM_MODEL 指向 vllm，两者必须来自同一份 4L8E 策略 |
| 只有一套文件，训练和推理都支持其格式 | 两个变量可以先指向同一路径，再执行 preflight 和 reload 确认 |
| 只有训练导出，推理需要不同命名、索引或嵌套配置 | 需要与训练权重配套的推理导出。直接复制目录或重命名不能转换格式 |

不要把变量指向旧实验的 step_2。原始模型目录用于初始化，B 和 D 的续训路径由测试自动生成。训练和推理配置维度相符只能证明结构兼容，Flash 身份仍需要通过模型导出记录确认。

### 2.2 设置路径

以下优先使用 EP 测试导出的 actor 和 vllm 两份目录。请修改模型、数据、结果三个绝对路径。数据目录需要 train.parquet 和 test.parquet，训练集至少 48 条可用记录，列名为 question 和 answer。

```bash
MODEL_ROOT=/models/DeepSeek-V4.1-Flash-4L8E
export RL_ST_MODEL="$MODEL_ROOT/actor"
export VLLM_MODEL="$MODEL_ROOT/vllm"
unset RL_ST_ALLOW_LEGACY_4L8E
export RL_ST_DATA=/data/gsm8k
export RL_ST_RESULT_ROOT=/output/hyper-rl-4l8e-resume
export RL_ST_DEVICES=0,1,2,3,4,5,6,7
export RL_ST_RESUME_MODEL=deepseek_v41_flash
export RL_ST_V41_MODE=validation_crop
export DEEPSEEK_V41_RUNTIME=compat
export RL_ST_BACKEND=host
export RL_ST_TIMEOUT=3600
export RL_ST_HCCL_BASE_PORT=62000
export HYPER_PARALLEL_PLATFORM=torch
unset EP EDP_SHARD DEEPSEEK_V41_HCPRE ENGRAM_ASSETS
# 若有独立的、与本模型匹配的 Engram 文件，在此取消注释并修改路径
# export ENGRAM_ASSETS=/models/DeepSeek-V4.1-Flash-4L8E/engram_assets.json
mkdir -p "$RL_ST_RESULT_ROOT"
df -h "$RL_ST_RESULT_ROOT"
```

- **减层模式** 必须显式选择 validation_crop。脚本自动设置该模式，直接调用 pytest 时要保留上述环境变量。HF 配置也必须声明 validation_crop。若旧导出没有标记，请先查清导出方式及 Engram 布局，不能为了通过检查而改成 full 或随意补字段。
- **镜像兼容性** 仓库对裁剪模式默认使用 compat，主要适配旧 A3 镜像。如果你已有同一 4L8E 模型在修复版镜像上跑通的 native 配置，执行 `export DEEPSEEK_V41_RUNTIME=native` 沿用它。切换 runtime 不会改变模型布局。
- **Engram** 优先使用 ENGRAM_ASSETS，其次训练目录中的 engram_assets.json。都没有时，框架会尝试从推理配置重建，裁剪模型需有 v41_engram_bucket_base 和 v41_engram_table_pad_multiple。不要挪用 4L4E 或 8L8E 资源。
- **磁盘与通信** 输出目录应支持符号链接，位于模型目录之外。预留 5 份模型、FP32 主参数、Adam 状态和临时空间。检查 62000–62099、62599、62600–62799 与其他作业无冲突。正式测试超时按单个作业计算，并非四个作业总计 3600 秒。

### 2.3 遇到 mode undeclared 时先检查模型目录

若日志中的 HF 和 vLLM 都指向 vllm 子目录，先只读查看同级目录。训练端配置通常来自对应的 hf 目录。先确认两者确实属于同一份导出。

```bash
parent=$(dirname "$(realpath "$VLLM_MODEL")")
find "$parent" -maxdepth 2 -name config.json -print
```

若有匹配的 hf 子目录，优先按以下方式指定。推理侧单独显示 undeclared 并不要求改写推理配置。

```bash
export RL_ST_MODEL="$parent/hf"
unset RL_ST_ALLOW_LEGACY_4L8E
bash tests/st/run_a3_4l8e_resume.sh check
```

若没有独立 HF 目录，保留已确认支持训练加载的原目录。仅当已核实是旧版 4L8E 减层训练导出且缺少模式字段时，在同一终端启用以下选项。不要用于全量权重或未经确认的推理专用格式。

```bash
export RL_ST_ALLOW_LEGACY_4L8E=1
bash tests/st/run_a3_4l8e_resume.sh check
```

兼容选项仅由本指南的 Bash 入口处理。检查通过后，继续使用第 3 节的 preflight、reload 和 resume，避免直接调用第 5 节的原生命令。
每次执行会在结果根目录生成独立的 legacy-4l8e-hf-* 目录，复制配置并补充 validation_crop，用符号链接引用已有权重。原始模型目录保持不变。
报告记录 original_hf、declared=false 和 mode_source=legacy_4l8e_override。显式冲突的模式、非 4L8E 布局仍会拒绝。
若缺少 Engram 所需的桶和对齐参数，请使用同一导出的 ENGRAM_ASSETS 文件。compat 仅控制镜像适配。
这个选项不转换参数格式，仍需以 reload 验证真实加载和发布。恢复正常导出后执行 `unset RL_ST_ALLOW_LEGACY_4L8E`。

### 2.4 复用 EP 测试的无 Engram 减层模型

优先使用 actor/config.json 已标记 validation_crop 的训练目录。推理端显示 mode undeclared 可以正常配对。
若原始 crop.json 记录 engram=false，且两端 engram_layers 和 actor/engram_assets.json 的 layer_ids 都是空列表，
本轮没有 Engram 层。日志中的 top_k=6 指 MoE 路由，不能用它判断 Engram 是否启用。

保留 actor/engram_assets.json，执行 `unset ENGRAM_ASSETS` 后使用配套资源。不要改写原始文件或把头数设为 0。
当资源中 layer_ids 明确为空且没有 num_heads 时，允许推理配置保留默认头数。明确存在但不一致的头数仍然报错。
空层配置会移除训练模板中的 Engram 规则并省略 vLLM 的 --engram-config。该场景验证一般续训能力，不能证明含 Engram 层的模型通过。
若配置包含实际层号或元数据冲突，请核对同一轮导出的训练端、推理端与资源文件，先不要继续训练。

## 3. 使用配套脚本分步验证

### 3.1 先做静态检查和自检

```bash
bash tests/st/run_a3_4l8e_resume.sh check
```

脚本会检查两端配置、4L8E、权重索引、数据、符号链接、设备、依赖和测试框架。关键预期如下。

| 字段或输出 | 预期 |
| --- | --- |
| num_hidden_layers / n_routed_experts | 两端均为 4 / 8 |
| num_experts_per_tok | 1 到 8 之间，按真实模型配置，不要求等于 8 |
| HF 顶层 model_type | deepseek_v4 或 deepseek_v41 |
| HF 顶层 architectures | 包含 DeepseekV41ForCausalLM |
| HF 的 v41_model_mode | validation_crop，在存在 text_config 时检查其内部字段 |
| 自检及入口收集 | A3 Linux 预期 136 passed，1 test collected，包含独立会话子进程清理自检 |
| 设备与数据 | 8 个可见训练设备，训练集至少 48 行，具备所需两列 |

检查使用 PyArrow 读取元数据，不显示具体样本。若缺少 PyArrow，先在训练环境准备对应读表依赖。工具自检是合成证据检查，尚未训练模型。

### 3.2 运行 V4.1 运行时预检

```bash
bash tests/st/run_a3_4l8e_resume.sh preflight
```

预期日志含 `model=validation_crop layers=4 experts=8 ep=1 edp_shard=1` 和 `model and runtime preflight passed`。该步骤准备 HF/vLLM 运行时视图、Engram 及兼容文件，不执行训练，不证明显存足够。

### 3.3 在 8 卡上验证两端加载及原权重重新发布

```bash
bash tests/st/run_a3_4l8e_resume.sh reload
```

此项实际占卡，请等它退出并释放资源后再跑下一项。特别适合首次使用单目录的场景。仓库的 _deepseek_v41_reload.py 会先生成一次，随后在不执行优化器更新的条件下发布同一 Actor，再生成一次。检查 Worker 版本从 0 到 1、非空响应掩码一致、贪心 Token 一致、有效位置的 LogProb 有限且绝对差不超过 0.01。预期日志有各 Rank 的 reload=0->1、mean_abs、max_abs，并以 completed reload 收尾。

这里的 0.01 仅属于原权重重载探针。持久化状态恢复仍要求严格一致。若单目录在本环节出现权重名称、分片索引、Engram 或推理加载错误，先确认配套 vLLM 导出，保留日志，不要放宽阈值。

#### reload 超差时的独立诊断

保持同一套环境变量、模型目录和运行模式，确认上一次作业已释放 8 张卡后单独执行。

```bash
bash tests/st/run_a3_4l8e_resume.sh reload-diag
```

诊断使用同一固定提示词，连续生成六次，期间不做优化器更新。默认使用 colocated、sleep_level=1。额外调用会改变执行历史，因此诊断通过后仍需重新跑原始 reload，不能直接跳到 resume。

| 对照 | 若超差，优先检查 |
| --- | --- |
| initial → repeat0、publish1 → repeat1 | 同版本重复推理的稳定性、批处理与调度 |
| repeat0 → wake0 | 仅休眠唤醒，未发布权重，检查权重恢复及缓存 |
| wake0 → publish1、initial → publish1 | 首次发布前后，检查 vLLM 初始导出与 Actor 的来源、加载精度和权重映射 |
| repeat1 → publish2 | 同一 Actor 再次发布，检查重复传输、加载和唤醒路径 |

每个 Rank 在断言前写入 `$RL_ST_RESULT_ROOT/reload-diag-<时间戳>-<PID>/reload-rank-<Rank>.json`。保留同名控制台 .log 和 8 份 JSON。outputs 记录各阶段版本、Token、Mask 和有效 LogProb。comparisons 中 over_atol 是有效位置从 0 开始的超差索引。Token 或 Mask 不一致时，先查生成分叉。若未收齐结果，检查控制台首个异常。

任一对照失败均返回非零。若只有跨首次发布的对照超差，说明差异集中在初始加载与发布后的两条路径之间，仍需核对权重，不能据此认定 IPC 损坏。保留 0.01 阈值。

#### 三项专项检查

check 会先运行独立的 CPU 对照，使用实际 StatefulDataLoader、48 个样本索引、逻辑 DP Rank 0、每批 2 条和 num_workers=0。无需启动分布式训练也可单独运行：

```bash
python -m tests.st._resume_loader_rng
```

查看两行 `[loader-rng]`。private_generator=false 是手动关闭隔离的旧行为对照，在 PyTorch 2.10.0 和 torchdata 0.11.0 上预期 iter_changed=true、tails_equal=false。private_generator=true 使用正式实现，必须为 iter_changed=false、tails_equal=true。两组均检查 Step 3 和跨 Epoch 的 Step 4 样本。详见[随机状态隔离设计](checkpoint_resume_loader_rng.zh.md)。

升级后必须使用同一新版本从头生成 A、C 基线，再从本次生成的 Checkpoint 运行 B、D。运行一次 resume 自动完成。旧格式可加载，不承诺复现旧版全局随机轨迹。逐 Rank 的 iter.before 和 iter.after 摘要必须相同，F 组两个恢复步骤的 CPU、设备 RNG 及下一输出也必须分别严格相等。

A/B 保留自然训练轨迹。VALID-004 的受控验证放在 C/D。C 在 Step 2 更新和发布完成后、调用真实保存函数前，分别从 CPU 和当前设备的默认生成器抽取 8 个随机数。D 在真实加载前采集起始状态。各 Rank 的 rng_control 记录 C 的 before、advanced 和 D 的 pre_load，包含状态及从副本计算的下一输出。观测动作不应推进训练随机数。

两种生成器必须分别证明受控抽取确实生效、保存内容与抽取后相等、加载前与目标不同、恢复后与目标一致。缺少有效对照时为 INCONCLUSIVE，保存或恢复结果不匹配时为 FAIL。rng_used 只展示自然或受控运行的净变化。旧版结果缺少受控证据，须重新运行四个作业。

已有同一套 4L8E 环境时，运行第 3.1 节 check 和第 3.4 节 resume 即可采集本轮专项证据。之前的 reload 结论独立保留。外层可能仍然返回非零，先保留本次输出，不要覆盖旧结果。

| 用例 | 每个作业 rank_*.json 的证据 | 判断 |
| --- | --- | --- |
| RNG 定位 | cpu_trace 按顺序记录 begin 后、恢复发布前后、iter 前后、取批前后、生成前的 CPU 状态摘要 | step 为当时已完成的步数。changed 相对上一次采集。只有相邻前后记录才能定位具体调用，跨事件变化需进一步排查 |
| Adam 推进 | adam 中每次更新的 before、after、status | counts 键为优化器序号、参数组序号，可附参数序号。检查每次推进 1、动量存在和非零。unknown 为缺证，counter_mismatch 为错误 |
| FP32 布局 | fp32 中的 model_dtypes、optimizer_dtypes、direct、independent、exported、bindings | 原生 FP32 要求可训练参数全部直接绑定、模型和优化器类型与数量相符、无独立导出。独立主参数存在时仍严格检查映射、导出内容和恢复一致性 |

result.json 的 jobs 下各阶段都有 diagnostics，按 Rank 汇总 CPU 状态变化位置、Adam 结果和 FP32 布局。详查时使用原始 Rank 文件。S0、S1、S2 和同阶段 RNG 仍严格比较。 coverage 中 native_only_records 表示原生 FP32 记录数，independent_fp32 为 NOT_COVERED 时不宣称验证了独立主参数。OBSERVED 只表示观察到该布局，是否通过仍以实际比较结果为准。完整 C/D 应有 16 份受控记录。

### 3.4 执行正式续训

```bash
bash tests/st/run_a3_4l8e_resume.sh resume
```

此命令仅执行一次。它调用 pytest，框架自动启动各阶段的 8 个进程。不要外套 torchrun、不要手动杀进程、不要改 max_steps。记下 Console log 和 Resume evidence 两行路径。脚本保留 pytest 退出码。

### 3.5 独立运行保存中断测试

沿用第 2 节的 A3、4L8E 和数据目录变量。先运行 `check`，确认 Linux 子进程清理自检通过。
若上一轮没有新版 C/D 受控 RNG 证据，请另跑一次 `resume`。两组测试可以独立执行，不能互相代替。
使用独占 8 卡的 Linux 训练环境，需要可读的 `/proc` 和子进程收养权限。
每个场景单独创建目录，保留约 5 至 6 份完整或部分断点，先按实测单份大小预留磁盘空间。

建议先跑已有断点回退，检查报告后再逐个运行其他三项。

```bash
df -h "$RL_ST_RESULT_ROOT" /dev/shm
export RL_ST_TIMEOUT=3600
bash tests/st/run_a3_4l8e_resume.sh txn-fallback
```

| 用例 | 命令参数 | 故障时点 | 恢复要求 |
| --- | --- | --- | --- |
| TXN-001 | txn-first | 第 2 步模型写完，尚未写 Rank 状态 | 拒载，确认无更早提交，在新目录从头重训并从新第 2 步恢复 |
| TXN-002 | txn-fallback | 第 4 步 Rank 1 至 7 已保存，Rank 0 尚未写运行状态 | 拒载第 4 步，从第 2 步重算第 3、4 步 |
| TXN-003 | txn-overwrite | 第 4 步已提交，再次保存同一步，旧标记失效后且新模型落盘前 | 拒载第 4 步，从第 2 步重算 |
| TXN-004 | txn-post | 第 4 步完成标记已替换，Rank 0 尚未返回 | 直接从第 4 步恢复，第 5 步开始更新 |

```bash
bash tests/st/run_a3_4l8e_resume.sh txn-first
bash tests/st/run_a3_4l8e_resume.sh txn-overwrite
bash tests/st/run_a3_4l8e_resume.sh txn-post
```

也可以用 `bash tests/st/run_a3_4l8e_resume.sh txn-all` 按编号串行执行，首个未通过即停。
该命令重新运行全部四项。每个子作业独立计时，超时或端口未释放时停止。
监督进程只终止本轮启动器及收养的后代，包含独立会话的推理进程。请勿手动强杀监督进程。

每个场景都固定 `max_steps=10`、`save_steps=2`、48 条样本、每轮 3 步。
首个子作业的退出码应为 `-9`，还要有 `hit.json` 和暂停在故障点的 Rank 0 被终止的记录。
对残缺目录，新进程调用真实分布式预检，8 个 Rank 都须明确报告缺少完成标记。
后续子作业正常退出，测试显式指定恢复目录，训练到第 10 步。
检查保存前、解码后和恢复生效后的状态、首轮发布、实际样本、跨轮迭代器 RNG、学习率衔接和优化器推进。
对原断点检查文件清单、长度和修改时间，恢复内容另做逐 Rank 状态比较。

按控制台打印的实际路径查看结果，保留报告、配置、探针和日志，避免打包权重。

```bash
cd "$RL_ST_RESULT_ROOT"
run=txn-fallback-替换为本轮目录后缀
cat "$run/report.md"
python -m json.tool "$run/result.json"
find "$run" -type d \( -name checkpoints -o -name '*-runtime' -o -name torch_extensions \) -prune -o \
  -type f \( -name '*.json' -o -name '*.yaml' -o -name '*.log' -o -name '*.md' \) -print0 |
  tar --null -T - -czf "$run-evidence.tar.gz"
cd -
```

仅 `PASS` 代表本场景通过。`INCONCLUSIVE` 表示证据不足，`FAIL` 时先查看报告中的原因和对应阶段日志。
本组验证单机进程树遭遇 SIGKILL 后的行为，回退路径由测试显式选择。
自动寻找断点、单 Rank 故障、掉电持久性、多机和训练精度一致性仍需分别验证。

### 3.6 断点损坏与兼容性测试

沿用第 2 节的 4L8E 模型、数据和结果目录。每条命令独立训练至第 2 步并正常停止。
新进程先加载未损坏的断点，比较 8 个 Rank 的保存、解码、恢复摘要和第 3 步样本。
对照通过后才执行负向测试。测试不会在损坏状态上更新模型，也不会修改既有 TXN 目录。

```bash
git pull --ff-only
git log -1 --oneline
df -h "$RL_ST_RESULT_ROOT" /dev/shm
bash tests/st/run_a3_4l8e_resume.sh check
bash tests/st/run_a3_4l8e_resume.sh err-meta
```

先看控制台输出的 `err-meta-*/report.md`。本组共 3 次启动，最后一次启动在同一组 8 个进程中分别执行 10 个预检。
每个视图单独复制元数据，其他文件只读引用本轮新断点。每项要求所有 Rank 都收到对应原因的预检拒绝。

| 用例 | 变化 | 预期 |
| --- | --- | --- |
| ERR-001～004 | 路径不存在、缺完成标记、缺进度、缺 Rank 3 目录 | 明确指出缺失对象 |
| ERR-007～009 | Schema 不支持、进度与标记步数不一致、标记声明 16 卡 | 拒绝不兼容元数据，仍在 8 卡上执行 |
| ERR-010～012 | 优化器拓扑 TP 值、FP32 主参数开关、Critic 归属变化 | 分别报告对应策略不匹配 |

随后执行实际加载组。预留至少两份完整断点的可用空间及日志空间。每个受损输入使用独立进程，临时分片副本在阶段结束后释放。

```bash
bash tests/st/run_a3_4l8e_resume.sh err-load
```

| 用例 | 变化 | 验收重点 |
| --- | --- | --- |
| ERR-005 | 在副本中截断模型分片 | 预检发现文件大小不匹配 |
| ERR-006 | 截断 Rank 3 的运行状态分片 | 运行状态含优化器、RNG 等，不能单独归因于 Adam |
| ERR-013 | 恢复时将 shuffle 从 true 改为 false | 预检拒绝采样配置变化，若放行则比较实际样本 |
| ERR-014 | 互换 Rank 0 和 1 的运行状态，适配目标元数据文件名 | 检查能否发现错误的 Rank 归属，比较解码状态 |
| ERR-015 | 保持 safetensors 文件长度与头部不变，翻转张量数据区一位 | 检查框架是否检测损坏及是否静默加载不同权重 |

也可用 `err-all` 共享一次基线和干净对照执行全部 15 项，或用 `err-005`、`err-006`、`err-013`、`err-014`、`err-015` 单独复测。
每次启动受 RL_ST_TIMEOUT 限制。进程异常、超时或干净对照失败会终止该组，未执行项不能计为通过。
新断点使用 Schema 3。每个 Rank 保存采样配置和按相对路径绑定的文件长度、SHA-256 摘要。
预检在 DCP 解码前验证采样配置、进度和分片。对旧 Schema 2 保留兼容加载并明确告警，无法追溯验证旧分片内容。
摘要用于发现意外损坏，不防护同时修改文件与清单的行为。校验会增加保存和恢复的磁盘读取量。
采样检查覆盖 shuffle、seed、批大小、样本数量与 DP 位置，无法识别长度相同的数据集内容替换。

修复回归请执行 `bash tests/st/run_a3_4l8e_resume.sh err-all`，15 项都应返回 `PASS preflight_rejected`。
若直到加载阶段才拒绝，记为 `rejected_only_after_preflight`。缺证或无法归因的异常计为 INCONCLUSIVE。
随后运行 `resume` 和 `txn-all` 确认新格式的正常续训及中断恢复。
静默样本偏移、静默状态偏移或错误放行均计为 FAIL。阶段退出码为 0 仅说明探针运行完成，最终看 result.json 中的 cases、errors 和 missing。

按控制台实际目录打包证据，保留报告、变更记录、Rank 结果和阶段日志，排除权重及引用视图。

```bash
(
  cd "$RL_ST_RESULT_ROOT" || exit 1
  run=err-load-替换为本轮后缀
  tar -czf "$run-evidence.tar.gz" --exclude=checkpoints --exclude=views \
    --exclude='*-runtime' --exclude=torch_extensions --exclude=wandb \
    "$run"/report.md "$run"/result.json "$run"/phase-*.log "$run"/phase-*.yaml "$run"/tx-*/*.json
)
```

## 4. 正式测试期间应看到什么

| 日志 | 作业 | 应执行的 Step | 来源和预期 |
| --- | --- | --- | --- |
| phase-1.log | A | 1、2、3、4 | Step 2 保存后原进程继续，保存 Step 4 |
| phase-2.log | B | 3、4 | 加载 A/checkpoints/step_2，验证同源分叉 |
| phase-3.log | C | 1、2 | Step 2 提交后所有 Rank 正常退出 |
| phase-4.log | D | 3、4 | 加载 C/checkpoints/step_2，验证正常重启 |

固定 max_steps=4、save_steps=2、训练及推理 DP8 TP1、EP1、CP1、每 DP 批量 2、每个 Prompt 4 个候选、micro_batch_size=1、response_mini_batch_size=8、seed=42、开启 Shuffle、FP32 主参数和变动 LR。Step 3 是首次恢复更新，Step 4 应进入下一 Epoch。关闭最终 HF 导出和评估，没有 hf 目录属于预期。同步 consumed_samples 和 consumed_tokens 可能一直为零，实际进度以样本轨迹为准。

运行中在另一终端查看启动日志中 Resume evidence 指向的目录。先设置 run 为该绝对路径，再执行 `ls -lh "$run"` 和 `tail -f "$run/phase-1.log"`，后续替换阶段编号。分布式启动器可能在子进程结束时才集中输出日志。

每步共 8 × 2 = 16 条 Prompt，配置每条生成 4 个候选。每个 Epoch 有 3 批。A 训练 4 步，B、C、D 各 2 步，总计 10 个逻辑更新。F 对比 A/B 的同源历史，N 用 C/D 验证正常退出，并独立预测恢复后采样顺序。

按 48 条、seed=42 和当前采样器，逻辑 DP 0 的样本索引应为下表。这里是数据集行索引，不是业务 prompt_id。跨 Epoch 出现相同索引可以合法。

| Step | Epoch | DP 0 样本索引 | 生成策略 → 更新后策略 |
| --- | --- | --- | --- |
| 1 | 0 | 29、12 | 0 → 1 |
| 2 | 0 | 28、20 | 1 → 2 |
| 3 | 0 | 13、6 | 2 → 3 |
| 4 | 1 | 13、10 | 3 → 4 |

在监控终端将 run 改为本轮真实目录。每阶段结束才会写出部分 Rank 文件。控制台打印可能有缓冲，尚未刷出日志不能单独作为挂起依据。

```bash
run=/output/hyper-rl-4l8e-resume/resume-替换为本轮编号
ls -lh "$run"
cat "$run/result.json"
npu-smi info
du -sh "$run"/[ABCD]/checkpoints 2>/dev/null || true
# 按当前阶段替换数字，仅在监控终端执行
tail -f "$run/phase-1.log"
```

## 5. 不使用配套脚本时的原生命令

若已按第 3 节完成测试，跳过本节。以下是从仓库直接运行的替代路径，先完成第 1 和第 2 节。原始 ST 会校验模型配对，但不会专门断言 4 层和 8 专家，请核对以下打印值。每步成功再进行下一步。

```bash
export HF_MODEL="$RL_ST_MODEL" TRAIN_DATA="$RL_ST_DATA/train.parquet"
export ASCEND_RT_VISIBLE_DEVICES="$RL_ST_DEVICES"
export EP=1 EDP_SHARD=1 CP=1 PCP=1 GLOBAL_PROMPTS=16 STEPS=4
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import os
from hyper_rl.config.deepseek_v41 import checkpoint_text
for name in ("RL_ST_MODEL", "VLLM_MODEL"):
    cfg = checkpoint_text(os.environ[name])
    print(name, cfg.get("v41_model_mode"), cfg["num_hidden_layers"], cfg["n_routed_experts"])
    assert (cfg["num_hidden_layers"], cfg["n_routed_experts"]) == (4, 8)
    if name == "RL_ST_MODEL":
        assert cfg.get("v41_model_mode") == "validation_crop"
PY
python -m pytest -q tests/ut/utils/resume_harness_checks.py tests/ut/utils/test_resume_diagnostics.py tests/ut/data/test_loader_rng.py
python -m tests.st._resume_loader_rng
python -m pytest --collect-only -q tests/st/checkpoint_resume.py
```

```bash
RUN=examples/gsm8k/scripts/run_deepseek_v41_parallel.sh
LOG_DIR="$RL_ST_RESULT_ROOT/preflight-$(date +%s)" PREFLIGHT_ONLY=1 MODE=train \
  timeout -k 60s "${RL_ST_TIMEOUT}s" bash "$RUN" 8 1 8 1
```

```bash
LOG_DIR="$RL_ST_RESULT_ROOT/reload-$(date +%s)" PREFLIGHT_ONLY=0 MODE=reload RELOAD_ATOL=0.01 \
  timeout -k 60s "${RL_ST_TIMEOUT}s" bash "$RUN" 8 1 8 1
```

```bash
set -o pipefail
python -m pytest -s -q tests/st/checkpoint_resume.py 2>&1 | tee "$RL_ST_RESULT_ROOT/resume-$(date +%s).log"
```

## 6. 结果判读与排查

先看 report.md 和 result.json，再查对应 phase 日志、phase-*.prepared.yaml（运行时实际配置）与 A、B、C、D 下的 rank_0.json 至 rank_7.json。EXITED 只表示作业退出。总状态 PASS 才表示本轮检查通过。FAIL 表示有明确差异或执行错误，INCONCLUSIVE 表示缺少证据，BLOCKED 表示环境阻塞。后三者都可能使 pytest 返回非零。

- 资源预检失败时，核对环境变量、实际路径、模型 config.json 和设备编号。
- 若报缺少模块或 wheel，确认执行 pytest 的 Python 与训练环境一致。不要替换为其他 HyperParallel 源码版本。
- 若卡住或报 HCCL 错误，保留首个报错 Rank 和阶段日志，核对端口、卡占用及磁盘，避免全局 pkill。
- 若 S0-S1、S1-S2、LR、RNG、DATA、policy 报错，保留原始证据。不要通过降低阈值或改总步数重跑来覆盖首次失败。
- 若只完成 A 或 C，保留对应 step_2 原目录，不要把中间状态当作整体验收通过。

### 6.1 检查报告与恢复来源

在正式任务结束后执行。先在当前终端设置 run 为本次 Resume evidence 的绝对路径。正常完成应有 5 个提交目录、32 份 Rank 记录。报告中核对 recipe=deepseek_v41_flash 和 v41 的 mode=validation_crop、layers=4、experts=8。此处读取少量 JSON，便于快速定位缺失产物。文件存在不能替代数值和状态比较。

```bash
python - "$run" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
r = json.loads((root / "result.json").read_text())
for key in ("status", "reason", "commit", "recipe", "v41", "checks"):
    print(key, r.get(key))
for group in ("errors", "missing"):
    print(group, len(r.get(group, [])), r.get(group, [])[:10])
for name, expected in {"A":[2,4], "B":[4], "C":[2], "D":[4]}.items():
    job = root / name
    missing = [i for i in range(8) if not (job / f"rank_{i}.json").is_file()]
    print(name, r.get("jobs", {}).get(name, {}).get("status"), "missing ranks", missing)
    for n in expected:
        p = job / "checkpoints" / f"step_{n}" / "checkpoint_complete.json"
        if not p.is_file():
            print("Missing", p)
            continue
        marker = json.loads(p.read_text())
        print(name, "expected", n, "saved", marker.get("step"), "world", marker.get("world_size"),
              "fp32", marker.get("optimizer_fp32_main_params"))
PY
```

### 6.2 按差异路径定位

| 看到的证据 | 优先检查 |
| --- | --- |
| V4.1 mismatch 或 mode 错误 | HF 与 vLLM 是否来自同一次导出，层数、专家数、压缩参数和 Engram 布局是否对齐 |
| 没有 prepared.yaml | 对应阶段开头的运行时准备、tokenizer、Engram 资源、符号链接权限和镜像依赖 |
| S0-S1 | 保存前模型和序列化前运行状态与 DCP 解码结果的首次差异。记录 Rank、字段和源 step_2 |
| S1-S2 | DCP 解码结果与实际恢复后状态的差异。检查主参数、Adam、Scheduler、RNG 和 Loader |
| DATA、epoch | Step 3 应为原 Epoch 的最后一批，Step 4 为新 Epoch 首批。检查样本顺序、seed 和 DP Rank |
| LR | 查看每次优化器更新前 lr 列表及调度后 after_lr，单看控制台最后一条 LR 不足以判断 |
| rng、next_rng | 分开看恢复时与首次生成前的 RNG。F 组按相同阶段对照，不要求重建前后随机状态恒定 |
| policy、served、publication | Step 3 请求与 Worker 应使用版本 2，更新后发布版本 3。缺少 Worker 版本属于证据不足 |
| VALID.inactive | 参数未实际更新或 Adam 无有效动量，检查梯度及奖励。仅能加载文件不足以证明恢复 |
| OOM、HCCL 超时 | 先定位最早失败的 Rank 和作业。后续通信错误可能是其他 Rank 退出所致 |

功能通过要求 S0、S1、S2 的已持久化状态严格一致，恢复后有实际更新且必要证据齐全。本轮没有冻结 Rollout 输入，不证明最终 Loss、Reward 或模型参数与连续训练逐位相同。没有验证断电、异常进程回退、EP、双机、PPO 或异步模式。

## 7. 打包本轮证据

打包前确认 run 为本次结果目录。以下命令只收集报告、配置、日志和 Rank 摘要，不包含模型和 Checkpoint。对外分享前检查日志和配置中的路径、提示词及敏感信息。

```bash
test -n "$run" && test -f "$run/result.json" || { echo "Check run path"; exit 1; }
(
  cd "$run"
  find . -maxdepth 2 -type f \( -name 'result.json' -o -name 'report.md' \
    -o -name 'phase-*.yaml' -o -name 'phase-*.log' -o -name 'rank_*.json' \) \
    -print0 | tar -czf ../"$(basename "$run")-evidence.tar.gz" --null -T -
)
echo "$run-evidence.tar.gz"
```

若尚未生成结果目录，请保留控制台日志、运行命令、Python 版本及 npu-smi info 输出。

另外保留同一次检查、预检和 reload 的控制台日志。遇到失败时，优先提供 result.json、首个异常的 phase 日志、相应 Rank 摘要、模型的层数与专家数、镜像和依赖版本。若尚未进入正式作业，请提供对应步骤的控制台错误即可。不要回传模型权重、优化器文件或包含凭据的完整环境变量。

**结论边界**　PASS 针对 4L8E、单机 DP8/EP1、当前训练配方和本轮证据。只验证恢复后的功能行为及持久化状态，不扩展至全量 Flash、EP8、双机、SIGKILL 故障恢复或训练精度一致性。
