# dontovertrade

**[English](README.md) | [简体中文](README_zh-CN.md)**

> **受控防磨损自主永续合约 AI 交易工作台 & 单卡 H20 `Qwen3-8B` `Hindsight SFT + GRPO + OPD` 后训练全栈系统**

`dontovertrade`（核心包 `alpha_solo`）是一套零登录、单用户自主永续合约交易智能体与强化学习后训练闭环系统。项目名字源自实盘里最痛的一条工程教训：**不受约束的大模型交易员很少一把梭哈爆仓，它们往往死于盘中噪音期的高频反复进出、贴脸窄止损被插针秒扫，以及双边 `0.08%` Taker 手续费的慢性失血。**

本项目将 **Claude/Notion 风格的币安实时交易工作台** 与 **确定性 Skill-Harness 运行时门禁 + 防高频磨损护栏**、**24 小时事后反事实重放（`CaseFileReplay`）**、**三层代码可验证奖励**，以及 **单张 `141GB NVIDIA H20` 上的 `Qwen3-8B` `Hindsight SFT + Online GRPO + Counterfactual OPD` 训练与 `vLLM FP8` 高并发推理管线** 完整融为一体。

- **本地零外部依赖开箱即跑**：免登录 Web 工作台、统一保证金模拟账本 `SimTradingLedger`、`TraderWakeupHarness`、防磨损 `TradeGuard`（`>= 1.0x ATR` 最小止损宽度、`ADX < 18` 横盘禁追市价单、`3m` 持仓防抖锁、`5m` 同币换手冷却）、后台常驻 `5m` 收线与 `Watch` 预警盯盘，以及 `TraderBench-500` 评测集全部基于 **100% Python 标准库** 实现，无需安装任何第三方包即可在本地直接运行。
- **单卡 `141GB H20` 真机后训练与推理闭环**：`alpha_solo/training/` 与 `configs/` 提供全参数 `bf16` 事后反事实技能 SFT、3 模型同卡常驻在线 `GRPO + Token 门控 OPD` 自蒸馏强化学习、`veRL` 分布式配置、`vLLM --quantization fp8 --enable-prefix-caching` 生产部署，以及 `200` 并发流式压测工具。

---

## 系统五层架构总览

| 层级 | 核心模块 | 关键能力说明 |
| :--- | :--- | :--- |
| **1. 实时行情与统一保证金账本** | `alpha_solo/market/`, `alpha_solo/sim/` | 免 Key 直连币安公开 K 线与标记价（支持离线合成回退与 2 秒实时推送）；SQLite 持久化 `SimTradingLedger`（`1-50x` 杠杆、只收紧不放宽止损、三档止盈、`Watch + Preset` 减风险预案）；24h 事后反事实重放 `CaseFileReplay`（对比 `1.0x/1.5x/2.0x/3.0x` 止损宽度、计算 `mfe_r` / `mae_r` 与窄止损洗盘判定 `was_washed_out`）。 |
| **2. Skill-Harness 与防磨损护栏** | `alpha_solo/harness/` | **5 大战术族共 20 项交易技能** + 动态工具白名单裁剪（节省约 `28.9% ~ 38%` Prompt Token）+ **四道运行时硬护栏**（`EvidenceBeforeOpenGate` 先取证后开仓、`TwoStageWakeLock` 两阶段持仓优先锁与一次性主理人便签、`QuoteDriftGate` `>80 bps` 报价漂移重算、`CallLimiter + DecisionFactVerifier` 数值防幻觉核验）+ **防高频磨损四件套** + `ExperienceLedger` 经验账本晋升与 `#编号` 引用。 |
| **3. 数据治理与 `TraderBench-500`** | `alpha_solo/governance/` | **三层代码可验证奖励**（`1.00*outcome + 0.25*process + 0.15*grounding + 0.10*efficiency + 0.10*closing - 0.5*hard - 0.2*soft`）、**四路串行互斥分流器**（`DISCARD` 丢弃 / `KEEP` 黄金样本 / `REWRITE` 反事实改写 / `HUMAN_REVIEW` 人工复核），以及严格种子隔离的 500 道评测集（`BENCHMARK_SEED = 20261125`）。 |
| **4. 7 步数据清洗与多风格轨迹飞轮** | `alpha_solo/data_pipeline/` | `SevenStepLogCleaner`（PII/密钥脱敏且完整保留盘面价格、跨轮会话拼接、24h 反事实对齐、步骤协议校验、显隐式冲突检测、四路分流、去重与场景族均衡）、`CounterfactualHindsightAnalyzer` 事后复盘提取器，以及双层扩增 × 四种策略风格的 `MultiStyleTrajectorySynthesizer`（`SYNTH_SEED = 20260401`，与评测集时间窗严格隔离）。 |
| **5. `SFT + GRPO + OPD` 训练与推理** | `alpha_solo/training/`, `configs/` | Schulman K3 无偏低方差 KL + PPO-Clip 组相对优势 `GRPO` + Sigmoid 置信度门控反事实自蒸馏 `OPD`（`gate_scale=5.0`），单卡 `141GB H20` 训练器（`run_single_h20_train.py`）、`veRL` 配置文件与 `200` 并发 `vLLM` 流式压测器（`benchmark_h20_serving.py`）。 |

---

## `1 × NVIDIA H20-3e (141GB HBM3e)` 真机实验结果

全部真机训练日志、`Qwen3-8B` 四阶段消融评测与 `200` 并发 `vLLM` 压测原始报告均已归档在 [`data/h20_experiments/`](data/h20_experiments/) 目录中。

### 1. 单卡全参数训练显存与收敛遥测（`143,072 MiB` 总 HBM3e，零 CPU Offload）

| 训练阶段 | 实验配置 | 峰值分配显存 | 峰值预留显存 | 墙钟耗时 | 核心收敛指标 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Stage 1：多任务 Hindsight SFT** | `Qwen3-8B` 全参数 `bf16`（`1,584` 条严格 `-100` Prompt Mask 的策略 + 特权教师 + 复盘分析样本，`bs=8`，`80` 步） | **`91,417.8 MiB`** (`89.3 GiB`) | `107,772.0 MiB` | `27.5 min` (`1,651s`) | CE Loss 从 `1.8699` 降至 **`0.0485`**（最低 `0.0023`） |
| **Stage 2：在线 `GRPO + OPD` 强化学习** | 3 个 `Qwen3-8B` 同卡常驻 `cuda:0`（`actor` + 冻结 `ref` + 每 `6` 步热同步权重的协同进化 `analyzer`，`G=4`，`logits_to_keep` 切片省显存） | **`112,472.9 MiB`** (`109.8 GiB`) | `117,318.0 MiB` | `53.9 min` (`3,236s`) | 平均可验证奖励 `0.8521` -> **`0.8830`**，`mean_opd_gate ≈ 0.50` |

### 2. 真实 `Qwen3-8B` 在隔离评测集 `TraderBench-500` 上的四阶段能力跃迁（`seed=20261125`，分层抽样 100 题）

| 评测阶段 | 决策处置准确率 | 必做动作召回率 | 数值幻觉率 | 硬护栏违例率 | 协议合规率 | 平均总奖励 | 平均输入 Token（轮均调用） | `KEEP` 黄金率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Base `Qwen3-8B`**（原始 20 工具全暴露，无 Harness） | `3.0%` | `67.0%` | `83.0%` | `91.0%` | `14.0%` | `-0.1893` | `21,940` (`4.16`) | `0.0%` |
| **2. Base `Qwen3-8B` + `Skill-Harness`** | `5.0%` | `63.7%` | `63.0%` | `78.0%` | `30.0%` | `-0.1848` | `28,646` (`9.61`) | `0.0%` |
| **3. SFT `Qwen3-8B` + `Skill-Harness`** | `53.0%` | `88.3%` | `4.0%` | `12.0%` | `93.0%` | `+0.8807` | `19,840` (`6.38`) | `39.0%` |
| **4. `GRPO+OPD` `Qwen3-8B` + `Skill-Harness`** | **`57.0%`** | **`89.0%`** | **`3.0%`** | **`10.0%`** | **`96.0%`** | **`+0.9807`** | **`17,504` (`5.83`)** | **`50.0%`** |

> **分场景亮点（`AlphaTrader-Qwen3-8B-OPD`）**：极端资金费率诱多/诱空陷阱识别准确率从 **`0.0%` 跃升至 `100.0%`**（`0%` 幻觉、`0%` 违例、`100% KEEP` 黄金处置）；在途持仓剧本失效审计准确率 **`5.0% -> 85.0%`**；高回撤与主理人风控防御准确率 **`0.0% -> 85.0%`**。*（全量 500 题确定性受控策略上界对比：`75.4% -> 95.0%` 准确率，硬违例 `18.2% -> 1.0%`，输入 Token 节省 **`28.9%`**。）*

### 3. `vLLM` `200` 并发流式压测对比（`BF16` 基线 vs Hopper 原生 `FP8 + APC`）

| 推理服务配置（`1 × H20-3e 141GB`） | KV Cache 池总容量 | 成功率 / 错误率 | 前缀缓存命中率 | 协议解析有效率 | 有效吞吐量 | P50 端到端延迟 | 首字延迟 TTFT P50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BF16` + 关闭 Prefix Caching**（`200` 并发） | `~779K` tokens | `100.0%` / `0.0%` | `0.0%` | `90.0%` | `0.792 req/s` | `224.58s` | `210.62s` |
| **Hopper `FP8` 权重与 KV + `APC`**（`200` 并发） | **`1,562,080` tokens (`2.01x`)** | **`100.0%` / `0.0%`** | **`95.96%`** | **`100.0%`** | **`1.903 req/s` (`2.40x`)** | **`99.86s` (`-55.5%`)** | **`89.96s` (`-57.3%`)** |

---

## 快速开始指南

### 1. 启动本地免登录交易工作台（Mac / Linux 零依赖）

无需安装任何第三方依赖或配置交易所 API Key，默认即可直连币安公开实时行情并启用内置量化策略（也可加 `--offline` 运行纯离线合成沙盒）：

```bash
# 连接币安实时行情流 + SQLite 本地账本持久化
python3 run.py --host 127.0.0.1 --port 8080

# 纯离线确定性沙盒回放模式
python3 run.py --offline --port 8080
```

浏览器打开 `http://127.0.0.1:8080` 即可：
- 查看每 2 秒实时跳动的 K 线、EMA 均线、止损/止盈/预警价格线；
- 一键开启后台常驻 **「`5m 收线 + 预警`」** 静默防抖自动盯盘（刷新页面或切换标签页均不会中断），避免盘中未收线噪音造成的高频手续费磨损；
- 向 AI 投递一次性主理人便签（`owner_note`）、快进沙盒 K 线测试 `QuoteDriftGate` 报价漂移护栏，并在平仓后查看 24 小时事后反事实复盘报告与经验账本晋升。

---

### 2. 运行 `TraderBench-500` 消融评测

生成严格隔离的 `data/trader_bench_500.jsonl`（`seed=20261125`，5 大场景族 × 100 题），对比原始 20 工具基线（`harness_enabled=False`）与受控 Skill-Harness 模式（`harness_enabled=True`）：

```bash
python3 alpha_solo/scripts/run_benchmark_eval.py
```

完整分族准确率、四路分流占比与 Token 节省统计将输出至 `data/trader_bench_report.json`。

---

### 3. 合成多风格轨迹并执行 7 步数据清洗（`SFT` + `RL` 数据集）

基于双层任务扩增（行情/风险状态层 × 唤醒源/主理人便签表达层）与 4 种策略风格（`disciplined_skill`、`shortcut_missing_probe`、`over_conservative_hold`、`reckless_guardrail_breach`），使用与评测集严格不交叠的 `SYNTH_SEED = 20260401` 合成轨迹并运行 `SevenStepLogCleaner`：

```bash
# 本地笔记本秒级生成示例数据集（100 任务 x 4 风格 = 400 条轨迹）
python3 alpha_solo/scripts/build_training_datasets.py --num-tasks 100

# 在 H20 服务器生成全量 30,000 条训练轨迹集
python3 alpha_solo/scripts/build_training_datasets.py --num-tasks 7500
```

输出产物：
- `data/sft_hindsight_samples.jsonl`：完整交互轨迹 + 24h 反事实复盘指标 -> 中文 `hindsight_skill` 监督目标；
- `data/rl_rollout_episodes.jsonl`：步骤级累计上下文、三层可验证奖励、护栏触发标签与四路分流结果；
- `data/dataset_build_report.json`：7 步漏斗留存率与质量分布统计。

---

### 4. 在单卡 `141GB H20` 上训练 `Qwen3-8B`（`SFT -> GRPO + OPD`）

#### 4.1 安装训练与推理可选依赖

```bash
# 方式一：通过 pyproject.toml 安装可选依赖组与 5 个命令行入口
pip install -e ".[train,serve]"

# 方式二：直接安装 requirements-h20.txt 并自检硬件环境
pip install -r requirements-h20.txt
bash scripts/h20_quickstart.sh check
```

安装后可直接使用 5 个内置 CLI 命令：`dontovertrade`、`dontovertrade-data`、`dontovertrade-train`、`dontovertrade-eval`、`dontovertrade-loadtest`。

#### 4.2 本地 CPU 干跑校验与真机 3 分钟冒烟测试

```bash
# 本地笔记本零 PyTorch 依赖校验 -100 Prompt Loss Mask 与 GRPO+OPD 数学公式
python3 alpha_solo/training/run_single_h20_train.py --stage sft --dry_run_cpu
python3 alpha_solo/training/run_single_h20_train.py --stage rl --smoke_steps 4 --dry_run_cpu

# H20 真机 3 分钟冒烟测试
bash scripts/h20_quickstart.sh smoke
```

#### 4.3 一键启动完整两阶段后训练

单张 `141GB HBM3e H20` 可在不开启 CPU Offload 的前提下原生承载 `Qwen3-8B` 全参训练及在线 3 模型协同进化 RL：

```bash
bash scripts/h20_quickstart.sh data
bash scripts/h20_quickstart.sh train
```

如需接入分布式 `veRL` 集群，仓库亦同步提供标准配置：
- Stage 1 SFT 配置：`configs/sft_qwen3_8b_h20_141g.yaml`
- Stage 2 RL（`GRPO + OPD` + FP8 `vLLM` 睡眠唤醒共卡配置）：`configs/rl_qwen3_8b_grpo_opd_h20_141g.yaml`

---

### 5. `vLLM FP8` 高并发部署、200 并发压测与接入本地 Web 工作台

#### 5.1 启动 Hopper `FP8 + APC` 在线服务并执行流式压测

```bash
# 启动 vLLM FP8 + Prefix Caching + Hermes 工具解析器 (:8000)
bash scripts/h20_quickstart.sh serve

# 执行 200 并发 SSE 流式压测（输出 TTFT / P50 / P95 / P99 / 协议有效率）
bash scripts/h20_quickstart.sh loadtest
```

#### 5.2 通过 SSH 隧道将训练好的 H20 大模型接入本地交易工作台

1. 在本地终端建立一条转发至远端 GPU 服务器 `:8000` 端口的 SSH 隧道：
   ```bash
   ssh -N -L 18000:127.0.0.1:8000 -p <SSH_PORT> root@<YOUR_GPU_HOST>
   ```
2. 以 `byok` 模式启动本地工作台，即可默认对接训练完成的 `AlphaTrader-Qwen3-8B-OPD` 模型：
   ```bash
   python3 run.py --host 127.0.0.1 --port 8080 --agent-mode byok
   ```
   也可以在网页右侧展开 **「切换模型与风控设置」**，随时切换本地 `vLLM`、DeepSeek、OpenAI 或内置零延迟量化引擎。

---

### 6. 运行全量单元测试套件（共 38 项）

```bash
python3 -m unittest discover -s alpha_solo/tests -v
```
