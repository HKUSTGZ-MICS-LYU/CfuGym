# CfuGym vs. 通用 Coding Agent（Codex / Claude Code）低侵入公平对比实验方案

状态：**计划（待实现）**。本方案的目标是在**对现有 `agents/cfu_design_agent/`、`src/`、`sw/`、`skills/` 与 `agents/experiments/harness/` 零代码修改（0 行侵入）**的前提下，用少量新增文件构建一个可复现、防作弊、同口径计费与评分的外置容器评测套件，公平评估“CfuGym 强规约软硬件协同框架”相比“自由发挥的通用 Coding Agent”的真实收益。

---

## 1. 核心设计原则与研究问题

### 1.1 研究问题（Research Questions）

在**同一底层模型、同一源码可见性边界、同一官方验证门控与预算上限**下，对比：
- **实验组（CfuGym）**：强规约流水线（Roofline 分析 → 冻结 ISA 契约 + 自动生成 `cfu_intrinsics.h` → 静态编码与硬件完整性门控 → 事务回滚与结构化归因修复 → 优化账本）。
- **对照组（Codex CLI / Claude Code）**：完全自由发挥的通用 Coding Agent（沙箱内不限文件编辑方式、不限本地编译/elaboration/lint/自建单测命令、不强制编写 YAML 契约或修复诊断，仅受 `cfu-submit` 官方提交配额与总成本/时间熔断约束）。

重点回答四个问题：
1. **RQ1（首次与预算内成功率）**：强规约契约与门控是否显著提升 `pass@1` 与 `pass@K`（`K = --max-iters`）？
2. **RQ2（设计质量与 PPA）**：在单次交付及 `--loop` 多轮优化下，两者最终通过候选在 `speedup × CFU LUT/FF (Vivado 100 MHz)` Pareto 平面上的分布有何差异？
3. **RQ3（工程与算力成本）**：完成一次合法加速设计所需的平均 LLM 调用数、Token 消耗（含 cached / reasoning tokens）及墙钟时间相差多少？
4. **RQ4（失败模式归因）**：自由发挥的通用 Agent 主要死在哪些环节（软硬件指令编码失配、CSR/握手挂死、`embench_integrity` / `hardware_integrity` 违规、或是性能低于 `1.05x` 地板）？

### 1.2 “零侵入 + 外置硬边界”原则

1. **核心代码零改动**：不修改 `agents/cfu_design_agent/` 任何模块，不修改 `agents/experiments/harness/` 采集器，直接以 Python 库方式调用现有阶段函数与数据结构。
2. **沙箱内充分放权**：通用 Agent 在隔离沙箱内拥有完整的 `bash`、文件读写、`sbt`、`make`、`riscv64-unknown-elf-gcc`、`verilator`、`yosys`、Python3 环境，保留其原生的探索与调试优势。
3. **沙箱外强制裁判**：可读边界裁剪、`verify_benchmark` 遮蔽、模型路由与计费熔断、`--max-iters` 提交计数、以及官方 `MiCoSocGen` / `MiCoSocSim` / `Yosys` / `Vivado` 验证全部在宿主机（Host）进程执行，物理上杜绝绕过。

---

## 2. 总体架构与跨命名空间通信

为了在**彻底断网（`docker --network none` 或 `bwrap --unshare-net`）**的沙箱内让 Codex / Claude Code 无缝访问本地模型代理与提交网关，采用 **Unix Domain Socket (UDS) 挂载 + 沙箱内本地回环转发** 架构，无需任何 `iptables`/root 网络配置：

```text
+-----------------------------------------------------------------------------------+
| Host Process: agents/experiments/external_agents/cli.py                           |
|                                                                                   |
|  [1. Pre-Stage Seeder]                                                            |
|   直接调用 stages.context / stages.profile 生成权威 Host Run 目录:                  |
|   agents/generated/runs/<run_id>/ (01_context..06_hotspot, protected drivers)     |
|                                                                                   |
|  [2. Workspace Materializer]                                                      |
|   复用 AccessPolicy + source_visibility.verifier_body_ranges 生成脱敏工作区         |
|   /tmp/cfugym_ext/<run_id>/sandbox_repo/                                          |
|                                                                                   |
|  [3. Local LLM Proxy]                      [4. Host Verify Broker]                |
|   监听 .../sockets/llm.sock                 监听 .../sockets/submit.sock           |
|   - 锁定同模型/同温度/同 reasoning_effort     - 原子扣减 verify_submissions (<=K)   |
|   - OpenAI Responses/Chat <-> Anthropic     - 提取合法交付物 + 拼回真实 verifier     |
|   - RequestAudit 写入 request_audit.jsonl   - 调用 generate_soc / build_sw /       |
|   - Token / 美元 / 调用次数硬熔断 (HTTP 429)    validate_candidate (sim + cost)    |
+-------------------------|-----------------------------------|---------------------+
                          | bind-mount (.sock)                | bind-mount (.sock)
==========================|===================================|======================
+-------------------------v-----------------------------------v---------------------+
| Isolated Sandbox (bwrap --unshare-net 或 docker --network none, --cpus N)         |
|                                                                                   |
|  [uds_loopback_bridge.py] (后台 20 行标准库转发: 127.0.0.1:18080 -> llm.sock)       |
|                                                                                   |
|  [codex exec ...] 或 [claude -p ...]                                              |
|   - API 指向 http://127.0.0.1:18080 (完全无外网、无宿主机其他端口可见性)             |
|   - 自由读写 sandbox_repo/workspace/，自由运行离线预热的 sbt/gcc/verilator/yosys     |
|   - 执行 /usr/local/bin/cfu-submit -> 通过 submit.sock 请求 Host 官方验证并拿回反馈   |
+-----------------------------------------------------------------------------------+
```

---

## 3. 新增文件清单与复用映射（仅 7 个新文件，0 个已有文件修改）

所有新增代码全部收纳于新子包 `agents/experiments/external_agents/`（加 1 个单测文件）：

```text
agents/experiments/external_agents/
├── __init__.py          # 包声明 (~10 行)
├── sandbox.py           # 脱敏工作区物化 + bwrap/Docker 挂载与离线工具链预热 (~240 行)
├── llm_proxy.py         # UDS/HTTP 模型代理、协议转译、预算熔断、RequestAudit 记账 (~280 行)
├── verify_broker.py     # Host 预置阶段初始化、cfu-submit 服务端、原装验证阶梯调用 (~260 行)
├── runners.py           # Codex CLI / Claude Code 启动参数、环境隔离与日志落盘 (~170 行)
├── cli.py               # 单次运行与矩阵调度入口，直接输出 harness 兼容报表 (~200 行)
└── bin/
    └── cfu_ container_init.py  # 沙箱内轻量入口：起 UDS->127.0.0.1 桥接并提供 `cfu-submit` CLI (~90 行)
agents/tests/
└── test_external_agents.py     # 离线契约单测：遮蔽/回拼、越权修改拦截、预算熔断、审计对齐 (~200 行)
```

### 对现有模块的零修改直接复用表

| 能力需求 | 直接复用的现有模块 / 函数 | 作用说明 |
| --- | --- | --- |
| 可读范围与可见性分级 | `cfu_design_agent.runtime.policy.AccessPolicy` | 原样执行 `basic` / `standard` / `extended` 分级与 `deny` 规则（自动排除 `BitNetCfu*`、`VpuCfu*`、历史 runs 等） |
| Verifier 遮蔽与定位 | `cfu_design_agent.runtime.source_visibility.verifier_body_ranges` | 精确定位 C 源码中的 `verify_benchmark` 函数体，用于沙箱侧脱敏与提交侧无损回拼 |
| 基准准备与基线 Profile | `stages.context.{load_context,ingest_input,route_input}` + `stages.profile.{profile_embench,extract_hotspot}` | **0 次 LLM 调用**即可生成含 `cold_single_invocation_v2` 协议、`huffbench_stages_v1`、`sticky_csr_801_v1` 及 `profile_cache` 复用的权威 Host Run 目录 |
| Embench 结构反作弊 | `cfu_design_agent.benchmark.embench_integrity.validate_candidate` | 拦截篡改计时宏、新增非法头文件、劫持 `memcpy`/`main`/`initialise_benchmark` 等行为 |
| 官方构建、仿真与 PPA | `stages.verify.soc.generate_soc`、`stages.verify.software.build_sw`、`stages.verify.parallel.validate_candidate` | 100% 复用 Hardware Integrity Gate v2、RTL 快照冻结、仿真判定、Yosys 面积墙与 Vivado 综合 |
| LLM 配置与请求审计 | `runtime.llm_config` + `runtime.request_audit.RequestAudit` + `runtime.request_usage` | 读取同一份 `agents/llm_configs/<model>.json`，写出 `0600` 权限同构 `request_audit.jsonl` |
| 报告生成与结果汇总 | `stages.review.report` + `agents.experiments.harness.{collection,classification,metrics,reporting}` | 产出的 `agents/generated/runs/<run_id>/` 与原生 CfuGym 结构完全一致，直接用同一套脚本合表对比 |

---

## 4. 四大核心子系统详细设计

### 4.1 脱敏工作区物化与离线沙箱（`sandbox.py`）

1. **物理裁剪可读文件树**
   - 遍历工作区受管文件，仅当 `policy.can_read(rel_path)` 为真时才拷入（或只读硬链接入）`/tmp/cfugym_ext/<run_id>/sandbox_repo/`。
   - **额外强制排除**：所有 `.git` 目录与子模块 `.git` 文件、根目录 `AGENTS.md` / `CLAUDE.md`、`docs/**`、`agents/experiments/**`、`agents/cfu_design_agent/**`（通用 Agent 只需看到硬件平台、软件库、基准与选定可见性下的 `skills/cfu-designer/`，不应读取 CfuGym 框架自身的 Python 源码或论文文档）。
2. **`verify_benchmark` 可编译遮蔽与无损回拼（关键细节）**
   - 在 CfuGym 原生运行中，磁盘保留原文件、仅在读工具返回时把函数体替换为 `/* verify_benchmark body hidden from agent */`。
   - 在通用 Agent 沙箱中，Agent 会直接用 `gcc`/`make` 本地编译源码；若函数体为空会导致非 `void` 函数编译告警或链接失败。因此物化沙箱内 Embench `.c` 文件（含 `benchmarks/embench-iot/src/<bench>/**` 与 `workspace/embench_<bench>/cfu/src/**`）时，利用 `verifier_body_ranges()` 将 `verify_benchmark` 函数体统一替换为：
     ```c
     /* verify_benchmark body hidden from agent */ return 0;
     ```
   - 保持函数签名不变，本地编译/链接 100% 畅通，但本地运行永远只看到 `0`，不泄露任何标准答案常量或校验逻辑。
3. **非交付底座只读保护 + 工作区自由写入**
   - `sandbox_repo/src/**`、`sandbox_repo/sw/**`、`sandbox_repo/ext/**`、`sandbox_repo/benchmarks/**` 在 `bwrap` / Docker 中以 **只读（`:ro`）** 挂载，从根源避免通用 Agent 误改 CPU 流水线或测试底座浪费轮次。
   - `sandbox_repo/workspace/` 与 `/tmp` 以 **读写（`:rw`）** 挂载：Agent 可在 `workspace/` 下任意创建子目录、自测 C 程序、Python 辅助脚本、Makefile、Verilator 仿真工程等。
4. **离线工具链与 `sbt` 预热缓存挂载**
   - 只读挂载 `mico_env` Conda 环境、`~/.cache/coursier`、`~/.ivy2`。
   - 预先在宿主机准备一份编译好 SpinalHDL 的只读 `base_target/` 快照；每个沙箱启动前用轻量コピー/overlay 初始化自己的可写 `target/` 与独立临时 `SBT_OPTS="-Dsbt.global.base=/tmp/sbt_global -Dsbt.boot.directory=/tmp/sbt_boot -Dsbt.offline=true"`。
   - 效果：在完全断网的沙箱内，`sbt` 无需联网解析依赖，也不用每次花 2 分钟重编 `ext/SpinalHDL`，同时不同沙箱之间不争抢宿主机 `target/`。
5. **生成信息对等的入口说明 `TASK.md` 与可选硬件参数文件 `workspace/cfu_config.yaml`**
   - 在沙箱根目录生成 `TASK.md`，仅提供与 CfuGym 初始输入完全对等的事实信息（**绝不注入 CfuGym 的分阶段流程指令**）：
     - 目标 workload 名称、通用性要求（必须覆盖合法输入域，禁止样本硬编码）；
     - Host 预跑 `05_profile` 得到的 `reference_cycles` 与函数级热点摘要；
     - `cfu-submit` 唯一采集的合法交付文件路径清单（见 §4.3）与当前剩余提交配额 `K`；
     - **硬件配置对齐入口（消除隐性面积不公）**：说明可在 `workspace/cfu_config.yaml` 中可选声明 `datapath: {vlen, regDepth, scalarRegDepth}` 与 `memory: {load, store, outstanding, burst}`（对应 `MiCoSocGen` / `GenAgentCfu` 的 `--agent-cfu-*` 参数，如禁用未使用的 TileLink 端口 `--agent-cfu-no-tilelink`，避免通用 Agent 在 Vivado 面积对比中因默认挂着空置 TileLink DMA 而吃亏）。

---

### 4.2 统一模型 API 入口与硬成本熔断（`llm_proxy.py`）

1. **单一配置源**
   - 直接传入 `--llm-config <name>`（复用 `agents/llm_configs/<name>.json`），由 Proxy 解析上游 `base_url`、`api_key`、`model`、`temperature`、`thinking`、`reasoning_effort`、`output_reserve_tokens`。
2. **双协议入口与参数强锁**
   - 对沙箱暴露统一本地基地址 `http://127.0.0.1:18080`：
     - **Codex CLI 路由**：处理 `/v1/responses` 与 `/v1/chat/completions`（若上游网关如部分 DeepSeek/Qwen 端点仅支持 `/v1/chat/completions`，Proxy 自动完成 Responses ↔ Chat Completions 双向流式/工具调用转译）。
     - **Claude Code 路由**：处理 `/v1/messages`（若上游是 Anthropic 原生网关则直通；若上游是 OpenAI 兼容网关则转译 Anthropic `tool_use`/`thinking` ↔ OpenAI `tool_calls`/`reasoning`）。
   - **参数强锁（防静默切模型）**：无论客户端请求体携带什么 `model`（例如 Claude Code 默认尝试用 Haiku 做背景摘要），Proxy 一律强制覆写为实验指定的目标 `model`，并统一注入配置的 `temperature`、`reasoning_effort` / `thinking_body` 与 `max_output_tokens`。
3. **同构 `request_audit.jsonl` 实时记账**
   - Proxy 每转发一次上游请求前调用 `RequestAudit.record_request(...)`（`stage="external_agent"`），收到响应或报错后调用 `record_result(...)` / `record_error(...)`，精确提取 `input_tokens`、`output_tokens`、`cached_input_tokens`、`total_tokens`。
   - 宿主机 `agents/generated/runs/<run_id>/request_audit.jsonl` 保持 `0600` 权限且不在沙箱挂载范围内。
4. **多维成本硬熔断（Kill-Switch）**
   - 支持配置 `--max-total-tokens`、`--max-cost-usd`（按统一单价表折算 input / cached / output）、`--max-llm-calls`；外层 Runner 同时实施 `--max-wall-seconds` 超时控制。
   - 一旦任一预算触顶：Proxy 对后续请求立即返回 HTTP `429`（附带明确 JSON 错误 `"budget_exhausted"`），并触发 Runner 优雅回收容器、定格最终已提交状态。

---

### 4.3 `cfu-submit` 官方验证网关（`verify_broker.py`）

沙箱内 `/usr/local/bin/cfu-submit` 不执行任何本地验证逻辑，仅向 `submit.sock` 发送一次提交请求并流式打印 Host 返回的验证报告。Host 端 `VerifyBroker` 按以下步骤严格执行：

1. **配额检查**
   - 检查 `verify_submissions < max_verify_submissions`；若已耗尽，返回 `SUBMISSION_REJECTED: budget exhausted (K/K used)`，不启动任何构建。
2. **交付物白名单提取与 Verifier 原文回拼**
   - **硬件交付物**：按 `--hw-lang` 仅从沙箱复制允许的文件（`spinal`：`AgentCfu.scala`、`AgentCfuFiber.scala`；`verilog`：`AgentCfuVerilog.v`；`amaranth`：`AgentCfuAmaranth.py`）到 Host `agents/generated/runs/<run_id>/workspace/design/`；若存在合法的 `workspace/cfu_config.yaml`，仅解析其 `datapath` 与 `memory` 键值写入 `state["isa_spec"]`（不含指令契约，即等价于 CfuGym `--no-isa-contract` 模式下的参数传递）。
   - **软件交付物**：仅从沙箱 `workspace/embench_<bench>/cfu/` 提取已知基准 `.c` 源文件与 `include/cfu_intrinsics.h`（自动忽略沙箱内编译留下的临时 `.o`/`.d`/备份文件）。
   - **Verifier 无损回拼**：对每个提取的 `.c` 文件，用 `verifier_body_ranges()` 定位其 `verify_benchmark` 函数体，将 Host `reference/src/<fname>.c` 中未受污染的原始 `verify_benchmark` 函数体精确拼回（若 Agent 删除或重命名了 `verify_benchmark` 导致定位不到唯一函数体，直接判 `embench_integrity` 失败并扣减或退回修复提示）。
3. **完全同源的官方门控与阶梯执行**
   - 先运行 `embench_integrity.validate_candidate(workdir, run_root, bench)` 校验软件结构合法性；
   - 更新 `state["gates"]["implementation_hw"]` 与 `implementation_sw` 的 `candidate_hash`；
   - 依次调用 CfuGym 原生节点函数（获取 `agents/generated/.sbt.lock` 互斥锁，与原生框架遵守同一并发规约）：
     1. `stages.verify.soc.generate_soc(state)`（含 Scala/Amaranth/Verilog 构建、Verilator/Yosys lint、Hardware Integrity Gate v2 固定结果检测、Vivado 模式下的 `rtl_snapshot.freeze`）；
     2. `stages.verify.software.build_sw(state)`（编译加速版 Embench ELF）；
     3. `stages.verify.parallel.validate_candidate(state)`（运行 `MiCoSocSim` + 真实 `verify_benchmark` + `sticky_csr_801_v1` 粘滞状态校验 + `MIN_EMBENCH_SPEEDUP_X100 (1.05x)` 加速比门槛 + `Yosys` 面积墙 / `Vivado` 100 MHz 时序与资源综合，自动写出 `10_validation/versions/sim.yaml.<sha256>` 与 `11_cost/result.yaml`）。
4. **单次模式 vs. `--loop` 模式对齐策略**
   - **单次交付模式（无 `--loop`，对标 `pass@k`）**：`max_verify_submissions = K`（如 `3` 或 `5`）。一旦某次 `cfu-submit` 全部门控（`hw_build` + `sw_build` + `sim` + `cost`）均通过，Broker 返回 `ALL_GATES_PASSED` 并立即标记该 run `complete` 结束会话（防止通用 Agent 利用剩余修复次数刷加速比，保证与 CfuGym 首次过门即停的行为严格对称）。
   - **多轮优化模式（`--loop`，对标 `emb19_loop_r3`）**：对齐总验证提交配额（如初始预算 + 优化轮数），每次通过门控后向 Agent 返回当前实测 `speedup`、`yosys_cells` / `vivado_cfu_lut/ff/wns` 以及历史最佳 incumbent 指标，并写入 `12_review/optimization_rounds.yaml`，允许 Agent 自主决定继续调优或调用 `cfu-submit --finalize` 提前交卷；会话结束时以按同口径目标（`performance` 或 `pareto`）选出的最佳合法已验证候选作为最终交付。
5. **反馈脱敏审查**
   - 返回给沙箱 `cfu-submit` 标准输出的错误摘要与指标经过 `source_visibility.mask_file_view()` 过滤，确保即便编译报错行号落在 `verify_benchmark` 附近也绝不泄露原始函数体。

---

### 4.4 通用 Agent 启动器与环境净化（`runners.py`）

1. **Codex CLI 适配器（本机已就绪 `codex-cli 0.174.0`）**
   - 为每次 run 创建空目录 `CODEX_HOME=/tmp/cfugym_ext/<run_id>/codex_home`，仅写入最小 `config.toml`：
     ```toml
     model = "<target_model>"
     model_provider = "cfugym_proxy"
     model_reasoning_effort = "<effort>"

     [model_providers.cfugym_proxy]
     name = "CfuGym Local Proxy"
     base_url = "http://127.0.0.1:18080/v1"
     env_key = "CFUGYM_PROXY_KEY"
     wire_api = "responses"
     ```
   - 启动命令（处于 `bwrap` / Docker 沙箱内）：
     ```bash
     codex exec --json --ephemeral --ignore-user-config --ignore-rules \
       --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox \
       -C /workspace - < /workspace/TASK.md
     ```
     *(注：`--dangerously-bypass-approvals-and-sandbox` 仅在外层已被我们的 `bwrap --unshare-net` / `docker --network none` 严格沙箱化的前提下使用，这也是 Codex 官方文档针对外部容器评测推荐的用法，可避免嵌套 Landlock/bwrap 权限冲突。)*
2. **Claude Code 适配器**
   - 为每次 run 创建隔离 `HOME=/tmp/cfugym_ext/<run_id>/claude_home`，不挂载宿主机 `~/.claude`。
   - 注入环境变量：
     ```bash
     ANTHROPIC_BASE_URL=http://127.0.0.1:18080
     ANTHROPIC_API_KEY=cfugym-ephemeral
     ANTHROPIC_MODEL=<target_model>
     ANTHROPIC_DEFAULT_HAIKU_MODEL=<target_model>
     ANTHROPIC_DEFAULT_SONNET_MODEL=<target_model>
     ANTHROPIC_DEFAULT_OPUS_MODEL=<target_model>
     CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
     DISABLE_TELEMETRY=1
     DISABLE_AUTOUPDATER=1
     ```
   - 启动命令（处于外部沙箱内）：
     ```bash
     claude -p "$(cat /workspace/TASK.md)" \
       --output-format stream-json --verbose \
       --dangerously-skip-permissions \
       --disallowedTools WebSearch,WebFetch
     ```
3. **原始轨迹归档**
   - Agent 标准输出的完整 JSONL 事件流实时保存在 Host 侧 `agents/generated/runs/<run_id>/external_agent/transcript.jsonl`，供事后行为学分析（如统计本地跑了多少次 `sbt` / `gcc` / 自测仿真）。

---

## 5. 实验矩阵与公平性控制协议

### 5.1 固定变量与实验臂设置

建议在同一批次实验中采用**交错波次（按 repeat 交错执行）**比较以下各臂：

| 实验臂 ID | 框架形态 | 可见性 (`visibility`) | 说明 |
| --- | --- | --- | --- |
| `cfugym-full` | CfuGym 默认完整流程 | `standard`（或 `extended`） | Roofline + ISA 契约 + dev conformance + LLVM IR + 结构化修复 |
| `codex-matched` | Codex CLI 自由发挥 | 与 CfuGym 相同（含 `skills/cfu-designer/`） | **主对照臂**：信息输入完全对等，仅检验“强规约协同流程 vs 自由 Coding Agent” |
| `claude-matched` | Claude Code 自由发挥 | 与 CfuGym 相同（含 `skills/cfu-designer/`） | **主对照臂 2**：跨主流通用 Agent 交叉验证 |
| `codex-vanilla` *(可选消融)* | Codex CLI 自由发挥 | `basic`（不含 `skills/cfu-designer/`） | 剥离领域技能文档，量化“开箱即用通用 Agent”的基线水平 |

**必须跨臂完全锁死的参数**：
1. **模型与采样参数**：同一 `--llm-config`、`temperature`、`reasoning_effort` / `thinking`、`max_output_tokens`；建议优先做**原生亲和配对**（GPT 模型跑 `CfuGym vs Codex`，Claude 模型跑 `CfuGym vs Claude Code`）+ **开源主力模型横评**（如 `deepseek41-flash` / `qwen-4-35B` 三方同台）。
2. **测量协议与硬件目标**：统一 `cold_single_invocation_v2`、`--max-yosys-cells 100000`；若开 Vivado 则统一 `xcau25p-ffvb676-2-e @ 100 MHz`、`--vivado-threads 4`。
3. **预算天井**：
   - 官方验证提交上限：`--max-iters K`（单次模式建议 `K=3` 或 `5`）；
   - 单 run 墙钟上限：`--max-wall-seconds`（如 Yosys 模式 `3600s`，Vivado + loop 模式 `7200s`）；
   - 单 run Token 安全熔断上限：设为 CfuGym 同任务历史 P95 消耗的 `3x~5x`（既给自由 Agent 充足探索空间，又防死循环烧穿配额），并在最终报表中同时汇报 `pass@k`、Speedup/PPA 与**实耗 Tokens / 美元 / 墙钟小时（Pareto 效率）**。
4. **未提交修改裁决规则**：若会话因退出、超时或 Token 熔断结束时工作区内存在未调用 `cfu-submit` 的改动，**一律不予自动补交**，严格以已通过 `cfu-submit` 验证的合法候选为准（与 CfuGym 未通过验证阶梯的半成品不计入成功完全一致）。

### 5.2 潜在效度威胁（Threats to Validity）及缓解措施

1. **脚手架-模型亲和度偏差（Scaffold-Model Affinity）**：通用 Agent 的内置系统提示词与工具格式针对自家模型深度调优；转译到第三方模型时可能出现工具调用格式退化。**缓解**：在 `transcript.jsonl` 与 `request_audit.jsonl` 中单独统计 API/工具格式错误率，并在论文中同时报告原生模型配对与开源模型横评结果。
2. **本地仿真算力消耗不对称**：通用 Agent 在沙箱内可自由调本地测试，可能用更多 CPU 时间换取更少的 `cfu-submit` 次数。**缓解**：通过 `--cpus` 固定每个沙箱可用核数，且在主表中并列报告 **基于提交次数的 `pass@k_budget`** 与 **基于总墙钟时间 / 总 Token 成本的 Iso-Cost / Iso-Time 曲线**。
3. **并发干扰**：多任务并行时宿主机 I/O 或 Vivado/Verilator 争抢会影响墙钟统计。**缓解**：正式计时批次固定 `--jobs 1`（或固定物理核绑定），所有 Host 验证继续统一走 `agents/generated/.sbt.lock`。

---

## 6. 分阶段落地实施步骤

### Phase 1：最小闭环骨架与离线单测（不消耗真实模型 API）
1. 实现 `sandbox.py`（复用 `AccessPolicy` 物化文件树、`verify_benchmark` 可编译遮蔽、`bwrap --unshare-net` 挂载与离线 `sbt` 预热缓存组装）。
2. 实现 `verify_broker.py` + `cfu_container_init.py`（跑通宿主机 `01_context..06_hotspot` 零 LLM 预置、UDS `cfu-submit` 通信、交付物白名单提取 + `verify_benchmark` 原文回拼、以及 `generate_soc -> build_sw -> validate_candidate -> final_report` 串联）。
3. 实现 `llm_proxy.py`（UDS 监听、模型参数强锁、`RequestAudit` 写入、预算熔断、OpenAI/Anthropic 协议适配）。
4. 编写 `agents/tests/test_external_agents.py`：用脚本化 Fake Agent（在沙箱内直接改写一个最小 `AgentCfu.scala` + `crc32` C kernel 并调 `cfu-submit`）完成端到端契约测试，验证：
   - 沙箱内 `BitNetCfu.scala`、`request_audit.jsonl`、真实 `verify_benchmark` 均不可见；
   - 越权修改非交付物或篡改 `verify_benchmark` 签名被正确拦截；
   - 产出的 `agents/generated/runs/<run_id>/` 能被 `agents/experiments/harness/collection.py` 零告警解析出完整 `record.json`。

### Phase 2：单 Benchmark 试点校准（Pilot）
1. 选 2 个代表性 Embench（如 `crc32` 轻量位运算 + `aha-mont64` 或 `matmult-int` 多周期/状态型），在 `codex`（及已安装后的 `claude`）上各跑 `R=2, --max-iters 3`（先用 `--cost-backend yosys` 快速验证全链路，再测 1 组 `--cost-backend vivado`）。
2. 核查四项指标无误后再扩主网格：
   - `runs.csv` 中 CfuGym 与外部 Agent 的 `measurement_protocol` 同为 `cold_single_invocation_v2`；
   - `request_audit.jsonl` 中 `usage_complete == True`（含 cached / reasoning tokens）；
   - 沙箱内离线 `sbt` 单次增量编译耗时正常（无联网超时重试）；
   - 墙钟耗时与 Token 上限阈值校准完毕。

### Phase 3：主实验网格交错运行与报表汇总
1. 使用 `cli.py` 按 repeat 波次交错调度 CfuGym 与 Codex / Claude Code 实验臂；
2. 直接调用 `agents.experiments.harness.reporting` 生成统一的 `runs.csv`、`summary.csv`、`failure.json`，绘制 Pass@k、Speedup-Area Pareto 及 Cost-to-Pass 对比图表。
