# CFU Design Agent：LLM × Benchmark 的 pass@1 / pass@3 / pass@5 实验矩阵设计

状态：已实现 —— 共享实验基础设施 `agents/experiments/harness/`，入口预设
`agents/experiments/run_matrix.py`（pass@k 矩阵）与 `agents/experiments/run_ablation.py`
（消融阶梯）（配套单测 `agents/tests/test_experiment_matrix.py`，62 项，不调用付费模型）。
范围：在现有 agent flow（`agents/run_cfu_agent.py` 全校验梯）下，对比 3 个 LLM 在 3 个
benchmark 上的成功率曲线 pass@{1,3,5}，每个实验单元重复 5 次（可调 3–5）。

---

## 1. 研究问题与判定口径

**问题**：在固定的 CFU 设计 agent flow（相同 prompt、相同校验梯、相同工具预算）下，
不同 LLM 把一个 workload 推进到 `status=complete`（全部 rung 通过：ISA 契约 → HW →
SoC 生成 → 一致性测试 → SW → 编译 → 仿真正确性 + ≥1.05x 加速 → Yosys 面积）所需的
尝试次数分布如何？历史 YAML-oracle 全梯对应 `conformance-mode=gate`；legacy
`full` 现在采用 agent 默认 `dev`。§12 v3 阶梯在 L0–L2 关闭 conformance、L3–L4
启用 dev 证据（promotion 关闭），比较各层启用能力范围内的完成率；dev 证据不是
YAML-oracle 判定，也不能声称通过了已关闭的一致性测试。

**一次 run 的成功判定**：只有 CLI `status=complete`（exit code 0）算 pass。
`planned` / `failed` / `blocked` 一律不算。

**attempt（尝试）定义**：一个候选进入验证梯的提交。
`--max-iters N` 限制最多 N 次候选提交（首次候选也计数）；提交前的答案修订或实现路由修复不消耗此额度。
因此 `--max-iters 5` 最多覆盖 **5 次验证提交**，恰好支持 pass@1…pass@5：

```
attempt_index = verify_submissions        # 历史报告缺少该字段时才回退到 repairs_used + 1
pass@k（单次 run 的贡献）= 1 当且仅当 run 成功 且 attempt_index <= k
```

- `pass@1` = 一次验证提交内通过（提交前可能发生不计入 `max-iters` 的答案修订）；
- `pass@3` = 在 3 次验证提交预算内收敛；
- `pass@5` = 在 5 次验证提交预算内收敛（= 本次 run 的 complete 率）。

**每个 (model, benchmark) 单元 R 次重复后的两个估计量都算**（同一份数据，两种口径）：

1. **预算口径（主指标）**：`pass@k_budget = (1/R) * Σ 1[t_i ≤ k]`，
   `t_i` 是第 i 次重复的 `attempt_index`（失败 = ∞）。衡量"给 k 次尝试预算的成功概率"。
2. **采样口径（副指标，标准 pass@k）**：把 R 次完整独立 run 当作 R 次采样，
   `pass@k_sample = 1 - C(R−c, k) / C(R, k)`，`c` = complete 的 run 数。
   衡量"独立采样 k 个完整 solution 至少一个可用的概率"。

> 口径说明（写进报告）：run 内不同验证提交不是 i.i.d. 采样（第 j 次候选以此前失败为条件），
> 所以主指标是"预算内收敛率"，采样口径才是文献标准 pass@k。显式 `verify_submissions` 计数
> 允许从 `--max-iters 5` 的轨迹精确推导 k=1/3；旧报告仍按 `repairs_used + 1` 近似回退。

---

## 2. 实验因子矩阵

| 因子 | 水平 | 说明 |
| --- | --- | --- |
| LLM（3） | `deepseek-pro`、`glm-5.2`、`gpt-5.6-terra` | 三个不同厂商/家族 |
| Benchmark（3） | `crc32`、`matmult-int`、`md5sum`（均 embench-iot） | 三种热点内核形态 |
| attempt 预算 k（3） | 1 / 3 / 5 | **不额外跑**：由单次 `--max-iters 5` run 的 `verify_submissions` 推出 |
| 重复 R | 5（配置项，下限 3） | 每个单元独立 run 5 次 |

**总规模**：3 × 3 × 5 = **135 次全梯 run**（R=3 时 81 次）。
试点阶段先跑 3 × 3 × 1 = 9 次。

### 2.1 模型选择（3 个）

| matrix 名 | `--llm-config` | 模型 | api_mode | 选择理由 |
| --- | --- | --- | --- | --- |
| `deepseekpro` | `deepseek-pro` | DeepSeek-V4-Pro | auto | 国产推理模型代表，DeepSeek 家族 |
| `glm52` | `glm-5.2` | GLM-5.2 | chat | 智谱家族；chat 全程回传 `reasoning_content`，失败归因可视性最好 |
| `gpt56terra` | `gpt-5.6-terra` | gpt-5.6-terra | auto | OpenAI 前沿基线 |

- 三个模型取自三个不同家族，避免同家族重复；`agents/llm_configs/` 里还有
  `kimi-k3`（Moonshot 家族、同样全程有 `reasoning_content`）可作为 `gpt-5.6-terra`
  的替换/追加水平，矩阵是配置驱动的，换水平只改一行。
- 已排除 `deepseek-flash2.json.dontuse`（作者显式标记弃用）。
- 已知观测性差异（不影响评分，影响事后分析）：DeepSeek 网关既不回 chat reasoning
  也无 `/responses`（thinking 抓不到）；GPT-5.6 只有 Responses summary。
  **失败环节记录不依赖 reasoning**（见 §9/§10：全部来自 gate/log 证据），reasoning
  只是分析素材。

### 2.2 Benchmark 选择（3 个，全 embench-iot）

选择标准：(a) 热点内核形态互补（难度梯度）；(b) 走同一套 harness（`--embench`，
Embench 自带 verify oracle + 参考周期），保证跨模型可比；(c) 已有可行性证据。

| matrix 名 | `--embench` | 内核形态 | 选择理由 |
| --- | --- | --- | --- |
| `crc32` | `crc32` | 查表 + 串行位运算，偏访存 | **难**档。本机已有 3 次完整 run 证据（1 complete @1.05x 擦线、2 次死于 `hw_conformance`），难度标定最好 |
| `matmultint` | `matmult-int` | 整数 MAC、计算密集 | **易**档。CFU 最经典的加速形态，能拉开模型差距（比拼数据重用/向量驻留） |
| `md5sum` | `md5sum` | 位运算轮函数、寄存器级重用 | **中**档。计算密集但结构不规则，考验 ISA 设计能力 |

- 备选（若试点发现 build/仿真时间或难度不合适可换）：`depthconv`（卷积 MAC）、
  `nettle-sha256`（位运算，sha 家族）、`huffbench`（分支/表混合）、
  `statemate`（控制流为主，最难档替代 crc32）。
- 刻意不混入 `--task`（自然语言）和 `--project-root`（C 工程）两种输入形态：三种
  input mode 的 harness、判定口径不同，混进来会把"模型差异"和"输入形态差异"混淆。
  输入形态可作为后续第二阶段的独立矩阵轴。

---

## 3. 固定控制变量（所有 run 完全一致）

| 项 | 取值 | 备注 |
| --- | --- | --- |
| 运行形态 | 默认 autonomous 全梯（`--apply-patch` / `--run-commands` 已是默认，旧 flag 为 no-op） | 不加 `--skip-sim` / `--skip-yosys` |
| `--max-iters` | 5 | 最多 5 次验证提交（包含首次）；提交前 answer/preverify 修复另有预算 |
| `--loop` | **关闭** | 否则成功后继续优化，pass 时点不干净 |
| `--visibility` | legacy `full` 矩阵固定 `standard`；§12 五层固定 `basic/basic/extended/extended/extended` | 新阶梯禁止全局覆盖；visibility 是层级维度 |
| conformance（§12 v3） | L0–L2 显式 `off`，L3–L4 显式 `dev`，promotion 关闭 | 不混用 `--no-conformance`；dev 是证据，不是 YAML-oracle gate |
| `--max-conformance-runs`（§12 v3） | harness 参数，默认 2，stage-local | 不是每 run 总共两次；放在 `--` 前，不可透传 |
| `--repair-routing` | `auto`（agent 路由） | 这是 agent flow 的组成部分 |
| `--software-change` | `auto` | 同上 |
| 工具预算 | 默认 `--max-tool-rounds 6 --max-tool-calls 24` | 不动 |
| `--profile-cache` | `on` | 参考/画像周期跨 run 复用（实测会 hit），把 harness 噪声从对比中去掉 |
| `temperature` | legacy 矩阵示例 0.7；§12 v3 通用命令显式 1.0 | harness 强制写入实验专用 config，不改原 config；同一批次保持一致 |
| 其余 thinking/reasoning_effort | 沿用各 config 的 `thinking: true, reasoning_effort: high` | 三模型保持同一 effort |
| 环境 | **所有外部调用统一在 conda 的 `mico_env` 环境内执行**：`conda run -n mico_env --no-capture-output python3 -B agents/run_cfu_agent.py …` | harness 默认 `--conda-env mico_env`（sbt/工具链/仿真器都在这个环境里）；`--conda-env ""` 可退回裸 python3 |
| 版本锚点 | 记录 `git rev-parse HEAD` + dirty 标记 + 三个实验 config 的 sha256 | 写入 `experiment.yaml` |

温度配置落地方式：`agents/llm_configs/` 已被 gitignore（只跟踪 `.md`），由 harness 生成
三个实验专用 config（不碰原文件）：

```
agents/llm_configs/<exp_id>-deepseek-pro.json   # 原 deepseek-pro.json + "temperature": 0.7
agents/llm_configs/<exp_id>-glm-5.2.json
agents/llm_configs/<exp_id>-gpt-5.6-terra.json
```

---

## 4. Run 命名方案（显式、有意义、可反推实验坐标）

框架侧 `--run-id` 只允许 `[A-Za-z0-9_-]+`（`artifacts._safe_run_id`），run 产物落在
`agents/generated/runs/<run_id>/`。harness 显式传 `--run-id`，命名模板：

```
<exp_id>-<model>-<benchmark>-r<RR>-mi<K>
```

| 段 | 含义 | 取值 |
| --- | --- | --- |
| `exp_id` | 实验批次 | `pk5-<yyyymmdd>`，如 `pk5-20260212` |
| `model` | 模型 slug | `deepseekpro` / `glm52` / `gpt56terra` |
| `benchmark` | benchmark slug | `crc32` / `matmultint` / `md5sum` |
| `r<RR>` | 重复序号（1 起） | `r01`…`r05` |
| `mi<K>` | attempt 预算（max-iters） | `mi5` |

示例：`pk5-20260212-glm52-matmultint-r03-mi5`。
基础设施重跑追加 `-infra<N>`（如 `...-mi5-infra1`），与模型失败严格区分（§10.3）。
分层消融实验（§12）在 `-mi<K>` 后追加 layer token（如 `...-mi5-l2-vis`）；
legacy 未消融 `full` 保持规范命名（不加后缀），但不是新阶梯的末层。
harness 侧实验输出目录按同样的 run name 组织，实现"目录名 ↔ 实验坐标"双向可读：

```
agents/generated/experiments/<exp_id>/
  experiment.yaml                    # 矩阵定义、git commit、config sha256、判定口径
  runs/<run_name>/
    cmd.txt  stdout.log  stderr.log  exit_code
    record.json                      # 单 run 采集结果（§9）
    failure.json                     # 仅失败 run（§10）
  results/runs.csv                   # 每 run 一行
  results/failures.csv               # 每个失败环节一行
  results/pass_at_k.csv              # 每单元一行，主/副指标
  results/summary.md                 # 人读汇总（矩阵表 + 失败环节分布）
```

---

## 5. 脚本设计：`agents/experiments/harness/` + 入口预设

实现拆成一套共享实验基础设施 `agents/experiments/harness/`（每模块一个职责），
入口只是薄预设：`run_matrix.py`（pass@k 矩阵）与 `run_ablation.py`（消融阶梯）
差别仅在 `--layers` 默认值（`full` vs `ladder`）与帮助文本；`run_sweep.py`
则按序把 embench-iot 全部 benchmark 各跑一次（默认单模型 `deepseek-pro`、
`--repeats 1`、严格按 suite 顺序不打乱）。所有预设都支持把 `--` 之后的参数
透传给 `agents/run_cfu_agent.py`，但 harness 自有 flags 会被拒绝。legacy `full`
可透传消融开关并按生效语义记录（`--no-isa-contract` 隐含 conformance off）；
§12 新五层禁止透传 `--no-isa-contract`、`--no-llvm-ir`、`--ir-features`、
`--no-conformance`、`--conformance-mode`、`--conformance-promote`、
`--max-conformance-runs`。最后一项是 harness 自有参数，须放在 `--` 前。
配套 `agents/tests/test_experiment_matrix.py` 单测，不需要付费模型。

| 模块 | 职责 |
| --- | --- |
| `layers.py` / `naming.py` / `scheduling.py` | 消融层词汇表、run 命名、矩阵展开与调度 |
| `locking.py` / `execution.py` | sbt flock shim、命令拼装、子进程执行、单 run 编排 |
| `parsing.py` / `collection.py` / `classification.py` | 输出解析、证据采集（record/failure）、失败与 infra 分类 |
| `metrics.py` / `reporting.py` | pass@k 估计、单元格指标、CSV/summary 聚合 |
| `configs.py` / `experiment.py` / `cli.py` | 温控 LLM config、experiment.yaml、CLI 与总流程 |

```bash
python3 agents/experiments/run_matrix.py \
  --exp-id pk5-20260212 \
  --models deepseek-pro,glm-5.2,gpt-5.6-terra \
  --benchmarks crc32,matmult-int,md5sum \
  --repeats 5 --max-iters 5 --temperature 0.7 \
  --conda-env mico_env --python "python3 -B" \
  --jobs 2 --timeout 10800 \
  [--dry-run] [--collect-only] [--aggregate-only] [--only glm52,matmultint,r03]
```

**流程**：

1. **预检**：对每个实验 config 跑框架自带连通性检查 `--test-api`（1 次小请求），
   不过就整批不启动；结果写入 `experiment.yaml`。
2. **矩阵展开 + 固定种子打乱**：展开 135 个 run，用固定 seed 打乱后**按 round-robin
   调度**（外层 repeat 序号、内层单元格）——同一单元的 5 次重复分散在不同时间段，
   把网关负载/时段漂移摊平到所有单元，而不是让某个单元独占某个时段。
3. **逐 run 执行**：拼装完整命令（§8），`subprocess` 捕获 stdout/stderr 到
   `runs/<run_name>/`，记录 exit code 与墙钟时间；单 run 设 `--timeout`（默认 3h），
   超时杀掉并按 infra 处理。
4. **断点续跑**：`record.json` 已存在且 `terminal=true` 的 run 跳过；`--only` 支持补跑
   指定单元格/重复。失败的模型 run **不**由 harness 重试（它就是数据）。
5. **采集 + 聚合**：每跑完一个 run 立即采集（崩溃不丢数据），批次结束后聚合出
   `pass_at_k.csv` / `failures.csv` / `summary.md`。

**并发**：默认 `--jobs 2`；run workspace 彼此隔离（`agents/generated/runs/<run_id>/workspace/`），
只有 sbt/sim 侧的共享状态需要互斥（见下节）。

### 5.1 并发与锁：sbt / RTL 仿真的互斥（关键实现点）

**锁的来源**：agent 的所有重活都以 `sbt` 为可执行入口（策略 `agent_access_policy.yaml`
的 `soc_generate_agent` / `soc_sim` / cost 的 `GenAgentCfu` 全是 `executable: sbt`），
`sbt` 进程之间会争：

- 仓库根共享的 `target/`（增量编译状态）与 `project/target`、sbt boot 锁；
- **仓库根共享的 `simWorkspace/`**（`MiCoSocSim` 在 sbt 里跑 SpinalSim/Verilator；
  访问策略里 `**/simWorkspace/**` 被 deny 也印证它不是 run 隔离的）；
- ivy / coursier 缓存锁。

**解法：`sbt` PATH shim + `flock` 全局互斥锁，粒度是"每次 sbt/仿真调用"**，
而不是整个 run——LLM 调用、`make` 软件编译、Yosys（各自 run 内输出目录）继续跨 run
并行，只有 sbt/RTL 仿真串行：

1. harness 在 `<exp_dir>/bin/` 生成 `sbt` shim（`write_sbt_shim`），内容要点：
   - 防递归哨兵（`CFU_EXP_SBT_SHIM_ACTIVE`，异常 PATH 时以 97 明确报错而不是 fork 炸弹）；
   - 从 PATH 里**逐条目过滤掉所有** shim 目录出现后 `command -v sbt` 解析出**真实 sbt 绝对路径**
     （系统或 conda 环境内的都行——harness 自己可能根本看不到 mico_env 里的 sbt），
     并显式拒绝解析回 shim 自身。**注意：这里不能用 `${PATH//:$SHIM_DIR:/:}` 模式替换**——
     harness 与 conda wrapper 会各前置一次 shim 目录（`<shim>:<shim>:…` 相邻重复），
     模式替换在相邻重复时会残留一份（第一个匹配吃掉了第二个需要的 `:`），sbt 解析回 shim、
     哨兵误报 recursion、退出 97，每次 sbt/仿真全灭（实测踩坑，已修 + 回归测试覆盖）；
   - `exec flock -x -w <timeout> <lock> <real-sbt> "$@"` 持锁执行。
   - shim 自身报错（`sbt lock shim:`）被归入 `infra_error`（走 `-infra<N>` 重试），
     永远不会记成模型失败。
2. **conda 激活的 PATH 遮蔽问题（必须处理，否则锁静默失效）**：`conda run -n mico_env`
   激活环境时把 `<env>/bin` 插到 PATH 最前，会把 shim 顶下去，`sbt` 直接解析到真 sbt，
   锁被绕过。因此 harness 组装命令时在 conda **内部**再包一层 `bash -c`，在激活完成之后
   重新把 shim 目录置顶：
   ```bash
   conda run -n mico_env --no-capture-output \
     bash -c 'export PATH="$1:$PATH"; shift; exec "$@"' cfu-exp-sbt-shim <shim_dir> \
     python3 -B agents/run_cfu_agent.py …
   ```
3. 锁文件默认 `<out-root>/.locks/sbt.lock`，**跨实验批次共享**，两个 harness 进程
   同时开跑也不会并发 sbt；等待上限 `--sbt-lock-timeout`（默认 4h，覆盖长仿真排队）。
4. `--no-sbt-lock` 可关掉（此时应 `--jobs 1`）；`flock(1)` 缺失时 harness 拒绝以
   `--jobs > 1` 启动。

代价（可接受、已知）：两个并发 run 交替使用不同 overlay 触发 sbt 增量编译状态互换，
会多付一些重编译时间（正确性不受影响）；换来的是 LLM 调用与非 sbt 环节的并行。

---

## 6. 单 run 命令模板

```bash
conda run -n mico_env --no-capture-output \
  bash -c 'export PATH="$1:$PATH"; shift; exec "$@"' cfu-exp-sbt-shim <shim_dir> \
  python3 -B agents/run_cfu_agent.py \
  --embench crc32 \
  --llm-config pk5-20260212-deepseek-pro \
  --run-id pk5-20260212-deepseekpro-crc32-r01-mi5 \
  --max-iters 5 \
  --visibility standard \
  --repair-routing auto \
  --software-change auto \
  --profile-cache on
```

（无 `--loop`、无 `--skip-*`；`--workdir` 为仓库根；`bash -c` 包装即 §5.1 的 shim 置顶，
`--no-sbt-lock` 时退化为直接 `conda run … python3 -B agents/run_cfu_agent.py …`。）

---

## 7. pass@k 汇总口径（`pass_at_k.csv`）

每行 = 一个 (model, benchmark) 单元：

| 列 | 含义 |
| --- | --- |
| `runs` | 完成的重复数 R |
| `complete_runs` | `status=complete` 的次数 c |
| `pass_at_1/3/5_budget` | 主指标 `(1/R)·Σ1[t_i ≤ k]` |
| `pass_at_1/3/5_sample` | 副指标 `1 − C(R−c,k)/C(R,k)`（k > R 时置 1 或 NA） |
| `attempt_index_median` | 成功 run 的验证提交数中位数（`verify_submissions`） |
| `first_try_rate` | = pass@1_budget |
| `pass_at_k_ci95` | 对 R 次重复 bootstrap（10000 次）的 95% CI（R=5 时很宽，如实报告） |
| `calls_mean`、`tokens_mean` | 平均 LLM calls / 平均 tokens（对全部非 infra run 取均值：失败 run 也消耗了 calls/tokens） |
| `verify_failures_mean` | 平均 Verify 失败次数：每 run 内被正确性验证（embench verify oracle / fail symbol / 参考结果比对）拒绝的仿真尝试次数，对全部非 infra run 取均值 |
| `tokens_per_complete_mean`、`wall_h_mean` | 成本维度（仅成功 run） |
| `speedup_x100_median`、`yosys_cells_median` | 成功 run 的质量维度（副结果） |
| `failure_classes` | 该单元失败环节分布摘要，如 `hw_conformance:2, sim_timeout:1` |

口径说明：`verify_failures` 数的是**验证被拒**的仿真尝试次数——超时、加速不到阈值、
harness 崩溃算 sim 失败但不算 Verify 失败；旧记录缺该字段时按"未知"跳过，绝不计 0。

---

## 8. 数据采集：单 run `record.json` 与 `runs.csv`

**采集来源映射**（按优先级，全部留证据路径，解析失败写 `parse_warnings` 而不是丢字段）：

| 字段组 | 来源 |
| --- | --- |
| `status`、`stopped_at`、`summary:`（cycles/speedup/yosys）、`token_usage:`、逐 stage 进度 | CLI stdout（`status=`、`stopped_at=`、`summary:` 块，`cli.py` 稳定打印） |
| `llm_request.config/model/base_url`、`visibility`、`profile_cache`、`tool_policy`、artifact 清单（含 sha256） | `<run>/run.yaml` |
| 每 rung 的完整 gate dict（`ok/errors/attribution/repair_decision/software_decision/verdict`）、`repairs used: N/M (iteration=N)` | `<run>/report.md` 的 `## Gates` / `## Validation Ladder`（`ast.literal_eval` 解析） |
| 消融开关（`## Ablation`）与 token 兜底（`## Token Usage`，CLI 未打印时用） | `<run>/report.md` |
| sim 证据（reference/cfu cycles、`speedup_x100`、`min_speedup_x100`、`attribution`） | `<run>/10_validation/embench.yaml`、`10_validation/sim.yaml` |
| `sim_attempts`、`verify_failures`（每次仿真尝试的 `parsed.verify` 判定与 `failure_observation.category`） | `<run>/10_validation/versions/sim.yaml.<sha256>`（每次尝试一份内容寻址版本文件；`run.yaml` 的 manifest 按 path 合并、只留最新条目，**不能**用来数尝试次数）+ `05_profile/embench.yaml`（参考结果比对基准） |
| 编译/仿真失败日志 | `10_validation/hw_build.yaml`、`sw_build.yaml`、`09_implementation/{hw,sw}_repair_feedback.txt` |
| conformance 明细（`verdict`、`oracle_failure`、`oracle_unattributed`、cases 计数） | `09_implementation/conformance/`、gate `hw_conformance` |
| 面积 | `11_cost/result.yaml` |
| repair 路由决策 | `12_review/sim_repair_decision.yaml`、gate `repair_decision` |

**`runs.csv` 列**（每 run 一行）：

```
exp_id, run_name, run_id, model_config, model, benchmark, suite,
layer, ablation_flags, ablation_observed, repeat, max_iters, verify_submissions,
max_verify_submissions, answer_repairs_used, max_answer_repairs,
preverify_repairs_used, max_preverify_repairs,
status, exit_code, stopped_at, failure_class, failure_rung,
repairs_used, attempt_index, pass_at_1, pass_at_3, pass_at_5,
sim_ok, sim_attempts, verify_failures, reference_cycles, cfu_cycles, speedup_x100,
yosys_cells, yosys_wire_bits, token_calls, token_in, token_out, token_total,
wall_seconds, profile_cache_status, visibility, infra_retries, parse_warnings,
run_dir, report_path, started_at, finished_at
```

其中 `attempt_index = verify_submissions`（成功 run 用于 pass@k；失败 run 也记录实际提交数；
旧报告回退为 `repairs_used + 1`）；`pass_at_k` 三列预计算成 0/1/空（失败 run 为空）；
`sim_attempts` = 该 run 实际执行的仿真尝试次数，`verify_failures` = 其中正确性
验证被拒的次数（口径见 §7）。

---

## 9. 失败环节记录（"记录失败环节"的落地）

### 9.1 失败环节分类（failure_class ← 判定规则）

| failure_class | 判定（`stopped_at` / gate 证据） | 语义 |
| --- | --- | --- |
| `input_or_policy` | `stopped_at=prepare_benchmark` 或 `load_context.denied` 非空 | 输入/权限问题（实验事故，不是模型失败，见 9.3） |
| `isa_contract` | `stopped_at=isa`（含 `status=blocked`） | ISA/契约 lint 不过 |
| `no_deliverable` | `implementation_hw/sw` gate `errors` 含 `no EDIT_BEGIN/FILE_BEGIN/PATCH_BEGIN deliverable` 或 `tool-intent preamble` | 模型只输出了计划/空 patch |
| `hw_build` | `stopped_at=hw_build` | Scala 编译 / SpinalHDL elaboration / Verilog 生成失败 |
| `hw_conformance` | `stopped_at=hw_conformance`（子类：`oracle_failure=true` → 测试无法编译/结构非法；`oracle_unattributed=true` → 差分不符但责任未定，两侧都可能是错的；两者皆 false → 硬件侧失败） | 差分微测试失败 |
| `sw_build` | `stopped_at=sw_build` | 内核编译失败 |
| `sim_correctness` | `stopped_at=sim` 且 `attribution` 含 verify fail / fail symbol | 结果算错 |
| `sim_timeout` | `attribution` 含 `timed out` | 挂死/死循环 |
| `sim_speedup_floor` | sim gate ok=false 且 `speedup_x100 < min_speedup_x100`（105） | 正确但没加速 |
| `sim_no_change` | sim gate 报 "no design change applied" | 根本没改设计 |
| `cost` | `stopped_at=cost` | 独立 CFU RTL 生成/Yosys 失败 |
| `infra_timeout` / `infra_rate_limit` / `infra_error` | harness 判定（9.3） | 非模型原因 |

`infra_rate_limit` 专指网关配额耗尽（`upstream error: 429` / `HTTP 429 Too Many Requests`）。2026-10-04 的消融矩阵 43 次尝试里有 30 次是 429，而当时没有 429 特征，全部被报成“agent produced no status= line (framework crash or launcher failure)”，看起来像框架崩溃；现在单独归类，并触发更长的退避。

每条失败都带 `budget_exhausted: true/false`（验证提交数是否达到 `--max-iters`；提交前独立预算耗尽不伪装成 VERIFY 额度耗尽）。

### 9.2 失败 run 的 `failure.json`（结构化失败环节档案）

```json
{
  "run_name": "pk5-20260212-glm52-crc32-r04-mi5",
  "terminal": {
    "status": "failed",
    "stopped_at": "hw_conformance",
    "failure_class": "hw_conformance",
    "failure_rung": "hw_conformance",
    "budget_exhausted": true,
    "verify_submissions": 5,
    "repairs_used": 4,
    "gate": {"ok": false, "verdict": "fail", "oracle_failure": true, "errors": ["..."]},
    "attribution": "Embench verify failed ...",
    "errors_tail": "…最后 60 行日志…"
  },
  "episodes": [
    {"round": 1, "kind": "repair", "trigger_rung": "hw_conformance", "target": "implement_hw",
     "decision_source": "fallback", "feedback_file": "09_implementation/hw_repair_feedback.txt",
     "outcome": {"rung": "hw_conformance", "ok": false}}
  ],
  "evidence": {"report": "...", "run_yaml": "...", "sim": "...", "conformance": "...",
               "llm_raw": ["09_implementation/llm_raw/hardware_2.txt"]},
  "spent": {"token_total": 512340, "wall_seconds": 2740}
}
```

`episodes` 覆盖每次 repair / `route_repair` 路由决策（`12_review/sim_repair_decision.yaml`：
`target/root_cause/reason/source=llm|fallback|fixed`），使"修了什么、谁决定修哪儿、结果如何"
完整可回溯；`failures.csv` 由这些档案摊平而成（run × 失败环节/修复回合）。

### 9.3 模型失败 vs 基础设施失败

harness 重试只针对 infra：API 5xx/**429 配额耗尽**/连接失败/网关抽风、sbt/Verilator 进程崩溃、磁盘/超时。
特征判定 + 人工复核标记 `infra_suspect`。infra 失败**换新 run_id（`-infra<N>` 后缀）重跑
最多 2 次**；模型产出的失败（编译错、验证错、超时……）永不重跑。两类在 `runs.csv` 里
分开统计，`summary.md` 单列一张"infra 事故表"，防止把网关抖动算成模型能力。

归因细节（2026-10-04 实测补齐，30 条记录里 10 条被改判）：

- SDK 的 `APITimeoutError: Request timed out.` 归 `infra_timeout`（旧规则要求附近出现
  LLM/API/endpoint/gateway 字样，因此 8 次读超时被误报成"framework crash"）；
- `native stage failed: ... gate rejected delivery`（模型反复提交却被 stage gate 拒绝，
  直到 native loop 回合耗尽）归 **`no_deliverable`（模型失败）**，不再当 infra 排除；
- **已完成的 run 永不算 infra**：曾经有一条 complete 的 run 仅因输出里夹了一句无关的
  `upstream error: 500` 被判 infra，白跑一次重试；
- **run-id 复用会污染记录**：run 名是确定性的，重跑同一实验会写进同一个
  `agents/generated/runs/<run_name>/`，而框架的 `run.yaml` 是"合并清单"，会保留上一轮的
  `created_at`/**终态 status**。因此现在**每次尝试前把已存在的同名框架目录改名归档**
  （`<name>.superseded-<UTC>`），collector 也会在"本次尝试没有 `status=` 行、且框架文件
  mtime 早于本次开始"时忽略外来证据并记 `parse_warnings`。2026-10-04 有 29/30 条记录
  混了两轮，重跑请换 `--exp-id`（或先归档旧目录）。

重试前会**退避**（默认 `--infra-backoff 60` 秒，按 1.0–1.5 倍抖动；429 用
`--rate-limit-backoff 300` 秒，取两者较大值）。2026-10-04 的实测是:立即重发的 24 次
infra 重试里有 19 次再次拿到 429 —— 没有退避的重试只是在继续撞限流池。
并发本身也会放大限流：同一网关跑矩阵时用 `--jobs 1`（或调低模型并发）比事后重试更有效。

---

## 10. 执行计划

| 阶段 | 内容 | 规模 |
| --- | --- | --- |
| P0 预检 | 3 个实验 config `--test-api`；每个 benchmark 用最便宜模型跑 1 次 `--max-iters 1 --skip-yosys` 的短烟测（只验 harness/编译/仿真链路，不进统计） | 3 + ≤3 |
| P1 试点 | 完整矩阵 × 1 次重复，跑通采集/聚合，实测单 run 墙钟与 token 成本 | 9 |
| P2 正式 | 补齐到 R=5（round-robin 调度，断点续跑） | +126 → 135 |
| P3 聚合 | `pass_at_k.csv` + `summary.md` + 失败环节分布；（可选）对 `crc32` 这类擦线单元加做 R=10 收窄 CI | — |

墙钟粗估（P1 实测后修订）：单 run 全梯 20–60 min → 135 run 顺序执行约 45–135 h，
`--jobs 2` 减半。token 成本以 P1 的 `token_usage` 外推，先出预算再放量。

**备选增强**（不在本期范围）：
- 严格反推对照组：对同一批单元补 `--max-iters 1` / `--max-iters 3` 各 R 次，
  验证"由 mi5 轨迹推 k=1/3"的近似误差（§1 口径说明）。
- temp=0.2 敏感性对照（验证结论对温度不敏感）。
- 第二矩阵轴：`--task`（自然语言）/`--project-root`（C 工程）输入形态。

---

## 11. 风险与缓解

| 风险 | 影响 | 缓解 |
| --- | --- | --- |
| 现有 config 默认 temperature=0 | 重复之间几乎同解，pass@k 失真 | 实验 config 强制 temperature=0.7（§3），并在报告注明 |
| repair prompt 含 `(repair i/N)` 总预算 | mi5 轨迹反推 k=1/3 是近似 | 报告注明；可选严格对照组（§10 备选） |
| benchmark 难度不均（crc32 可能全员低 pass） | 单元格差异被难度吞掉 | 难/中/易三档是刻意设计；P1 看分布后可换备选 benchmark |
| 仿真墙钟长、Yosys/sbt 重 | 135 run 时间成本 | `--profile-cache on`、`--jobs 2`、断点续跑、P1 实测后定放量 |
| **并发 run 争 sbt / `simWorkspace/` / `target/` 锁** | 构建损坏、仿真互踩、结果不可信 | sbt lock shim：调用粒度 `flock` 全局互斥（§5.1）；conda 激活 PATH 遮蔽由 `bash -c` 置顶修复 + 防递归哨兵；锁文件跨批次共享 |
| 网关抖动被算进模型失败 | 结论偏差 | infra 分类 + `-infra<N>` 重跑 + 事故表（§9.3） |
| R=5 的置信区间宽（每次重复 20pp） | 只能看大差异 | 如实报 bootstrap CI；关键单元格追加 R=10 |
| `report.md` 的 Gates 是 Python dict 文本 | 解析脆 | `ast.literal_eval` + 多来源兜底 + `parse_warnings` 字段，不静默丢数据 |
| 并行写 profile cache | 数据竞争 | 框架已有内容寻址 key；P0 烟测验证并行写一次 |

---

## 12. 分层消融实验（ISA Contract → visibility → dev conformance → LLVM IR）

矩阵第三根轴采用 **L0–L4 累加阶梯，无 X 交叉组**，方案标识
`ablation_scheme='isa-visibility-devconf-ir-v3'`。依次加回 ISA Contract →
额外 visibility → dev conformance → LLVM IR：

| layer | ISA Contract | 固定 visibility | 显式 conformance mode | LLVM IR | 相对上一层新增 |
| --- | --- | --- | --- | --- | --- |
| `l0-none` | off（`--no-isa-contract`） | `basic` | `--conformance-mode off` | off（`--no-llvm-ir`） | 基线：agent 自拟指令和 intrinsic header |
| `l1-isa` | on | `basic` | `--conformance-mode off` | off（`--no-llvm-ir`） | ISA Contract：contract 阶段产出 `isa_spec` |
| `l2-vis` | on | `extended` | `--conformance-mode off` | off（`--no-llvm-ir`） | repo/skills/SpinalHDL 按需可读范围 |
| `l3-devconf` | on | `extended` | `--conformance-mode dev` | off（`--no-llvm-ir`） | agent 自编 C 测试的 dev conformance 证据 |
| `l4-ir` | on | `extended` | `--conformance-mode dev` | on | `.ll` / feature-XML 静态证据与 `ir_features` |

各层由 harness **显式设置 `--conformance-mode off/dev`，不混用
`--no-conformance`**；所有新层关闭 promotion（`conformance_promote=False`）。
`dev` 模式让 agent 在 `workspace/dev_tests/` 写自由 C 测试，通过有预算的
`run_conformance` 收集证据；它不是 YAML-oracle gate，`sim` 仍拥有 workload
正确性判定。`gate` 才是旧的 YAML oracle 关卡，dev/gate 样本不能混为同一条件。

**`--max-conformance-runs` 是 harness 新参数，默认 2，含义是 stage-local 预算，
不是整个 run 只能调用两次。** 该参数必须放在裸 `--` 前，不能透传给 agent。

### 12.1 visibility-none 的操作定义与解释边界

CLI 最低档为 `basic`，没有名为 `none` 的 visibility 参数。
**visibility-none = 无额外 repo/skills/SpinalHDL visibility**，不等于零源码：
workload、接口与必要 scaffolds 仍可见，无 ISA Contract 时 intrinsic 模板仍可提供。
`extended` 是策略允许的按需读取，不表示预读整个仓库或绕过 deny 规则。

这是**累加而非全因子设计**：L1−L0 为 basic、无 IR 时的 ISA 增量；L2−L1 为
已有 ISA、无 IR 时的 visibility 增量；L3−L2 为 ISA + extended、无 IR 时的 dev
conformance 增量；L4−L3 为 ISA + extended + dev 时的 IR 增量。五层不能独立识别
全部主效应和交互项，也不能将条件差异泛化成任意组合下的独立因果贡献。
R=3–5 时步长大、区间宽，应披露重复数和不确定性。IR `auto` 可能导出标记为
approximate 的静态证据（如降到 `rv32imc`），不是精确目标指令、实测周期或加速保证；
应披露 strict/approximate/失败/缺失状态。

### 12.2 入口、固定维度与通用运行命令

`agents/experiments/run_ablation.py` 默认 `--layers ladder`，即
`('l0-none', 'l1-isa', 'l2-vis', 'l3-devconf', 'l4-ir')`；matrix/sweep 保留独立
`--layers full` 默认。锁、infra 重试、采集与聚合复用共享 harness。
新阶梯禁止全局 `--visibility`（即使值相同），也不应追加全局 conformance flag。
`--` 后禁止 `--no-isa-contract`、`--no-llvm-ir`、`--ir-features`、
`--no-conformance`、`--conformance-mode`、`--conformance-promote`、
`--max-conformance-runs`，以免破坏层级维度和预算。其他参数仍遵守 harness 保留规则。

以下命令适用于任意已配置模型及 benchmark；将占位符替换为新唯一 ID、逗号分隔的
模型**配置名**和 benchmark 列表。本文档更新不启动实验：

```bash
EXP_ID="<new-unique-v3-experiment-id>"
MODELS="<config-name[,config-name...]>"
BENCHMARKS="<benchmark[,benchmark...]>"
python3 agents/experiments/run_ablation.py \
  --exp-id "$EXP_ID" --models "$MODELS" --benchmarks "$BENCHMARKS" \
  --layers ladder --repeats 3 --max-iters 5 --max-conformance-runs 2 \
  --temperature 1.0 --jobs 1 --conda-env mico_env \
  -- --cost-backend vivado
```

**先在裸 `--` 前加 `--dry-run` 看计划**（不能加到透传段末尾）：只打印命令、
写规划产物，**不会实际调用 LLM 或执行工具链**。一模型、两 benchmark、R=3 时，
5 层 × 1 × 2 × 3 = **30 个计划 run，不含 infra 补跑**。去掉 `--dry-run`
才开始 autonomous 实验；这里没有执行任一种。换成 matrix 入口时保留显式
`--layers ladder` 即可，勿再加 conformance/global visibility flag。
移除 `-- --cost-backend vivado` 尾段则使用默认 Yosys，**不会产生 Vivado 资源数据**。

| 别名 | 新调度目标 |
| --- | --- |
| `none` / `l0` | `l0-none` |
| `isa` / `l1` | `l1-isa` |
| `visibility` / `vis` / `l2` | `l2-vis` |
| `l3` / `conf` / `conformance` / `devconf` | `l3-devconf` |
| `l4` / `ir` / `llvm-ir` | `l4-ir` |

### 12.3 legacy full、归档与元数据

- **`full` 独立于新五层，不是新末层或 `l4-ir` 别名**：保留未消融 matrix/sweep
  flow，run 名无 layer 后缀；新 `full` 使用 agent 默认 `dev`，不等于历史带
  YAML-oracle gate 的 `full`。复现后者须显式指定 `--conformance-mode gate`，勿混合统计。
- **旧 `l3-ir` 与 `l2-conf` 均为 archive-only**，不接受新调度。旧批次可以
  `--aggregate-only`；不能将旧层重解释为新 visibility/devconformance/IR 层。
  `conf/conformance` 现在指向 `l3-devconf`，不再指向归档 `l2-conf`。
- **方案与 schema 隔离**：v3 元数据写入
  `ablation_scheme='isa-visibility-devconf-ir-v3'` 和层级控制量，必须使用新唯一
  `--exp-id`。新 schema 不能与旧 `isa-visibility-ir-v2` 混用或续跑；旧批次按原方案
  聚合，不自动改名、迁移或并入新比较。`full` 不与新层混在同一批次。
- **单元格 = (layer, model, benchmark)**：除层级维度外固定预算和配置；§12 命令显式
  使用 temperature=1.0、jobs=1。新五层 run 名按 §4 追加 token，规模为基础矩阵的
  5 倍；一模型两 benchmark、R=3 为 30 个计划 run，infra 补跑另计。
- **采集与聚合**：保留 `layer`、预期 `ablation_flags`、实际 `ablation_observed`
  和各层控制量；不一致写入 `parse_warnings`。pass@k、失败分布和成本按层分格比较。
  Speed Up 仅统计有效成功样本，报告 **最低/最高/平均/中位数（min/max/mean/median）**；
  Vivado 资源采集 **实际 LUT/FF/BRAM/DSP**。无数据留空，不填零，且不得用 Yosys
  cells 替代 Vivado 资源；未启用 Vivado 或缺少实际报告时不臆造资源数。
- **成功口径**：被消融 rung 标记 `disabled`，不计入该层完整性要求；workload 正确性、
  加速与成本仍须通过。`complete` 不是关闭的 conformance 或一般语义正确性证明；
  dev conformance 是证据，promotion 关闭；`--dry-run` / `--skip-sim` 不能算 pass。
