# CfuGym 高层战略洞察：迈向顶尖开源框架与一流学术研究的差距与演进路线

> **文档定位**：基于 CfuGym 现有代码库架构（`VexiiRiscv/MiCoSoc` + `AgentCfuLib` + `cfu_design_agent` + `Embench/Custom Workloads` + `Yosys/Vivado PPA`）与近期实验数据（如 `sweep-full`），从**开源基础设施工程**与**计算机体系结构 / EDA / AI4Sys 学术研究**两个维度，系统梳理 CfuGym 的核心护城河、当前短板与高优先级突破方向。

---

## 0. 起点审视：CfuGym 已经做对了什么？（不可替代的护城河）

在讨论“还缺什么”之前，必须先锚定 CfuGym 已经建立的独特壁垒——这决定了它不是又一个“用 LLM 生成 Verilog 小模块”的玩具项目，而是具备成为领域基础设施潜力的系统：

1. **切中本质的学术第一性原理（ISA Contract as the Co-Design Seam）**
   - 传统自动指令扩展（如基于编译器 IR / e-graph 的方法）受困于源程序的语法与低级 IR 表达，难以从打散的移位、掩码或查表中逆向恢复高层算法语义（例如低位宽紧致打包、有限域代数、滑动窗口流式复用）。
   - 现有 LLM 软硬件工作大多割裂：软件侧固定 ISA 调优算子，硬件侧固定自然语言 Spec 生成 RTL。
   - CfuGym 抓住了**“谁拥有并定义 ISA 契约（Contract）”**这一软硬件协同的唯一公共接缝，让智能体从工作负载语义出发联合定义指令编码、状态模型、Intrinsic 接口与硬件数据通路。
2. **远超一般学术原型的“防线工程（Harness Engineering）”**
   - **可写面严格受控**：只读平台底座（`AgentCfuLib.scala`）与单次运行隔离的 Overlay（`AgentCfu.scala` / `AgentCfuFiber.scala`）解耦，既保留了寄存器堆、流水线、FSM 和 TileLink LSU 的表达力，又防止模型破坏总线与 SoC 基础设施。
   - **三方契约交叉校验**：Scala 声明 $\leftrightarrow$ 生成的 Verilog 译码器 $\leftrightarrow$ 编译产物 ELF 中的 `custom0` 机器字自动对齐，从机制上消灭了最常见的软硬件错位。
   - **同一设计实例的证据链绑定**：通过内容寻址快照（SHA-256）严格绑定仿真周期、软件产物与 Vivado Post-Route 物理实现报告，杜绝“测周期的 RTL 与测面积的 RTL 不是同一个版本”的常见评测漏洞。

```mermaid
flowchart LR
    subgraph Current["当前形态：强耦合的研究型单体仓库 (Research Monorepo)"]
        direction TB
        A["VexiiRiscv 分支 + MiCo/BNCFU 专项工程"] --> B["cfu_design_agent (环境与特定 LangGraph 紧耦合)"]
        B --> C["本地 Conda + 商业 Vivado 重工具链"]
    end

    subgraph Target["目标形态：社区标准评测底座 + 顶会级研究闭环"]
        direction TB
        D["CfuGym Core (Agent 无关的标准化 Gym API / 容器化沙箱)"] --> E["Reference Agents + 多前端硬件抽象 (SpinalHDL & Verilog)"]
        E --> F["完备语义 Oracle + 代价感知协同模型 + 演化 Pareto 探索"]
    end

    Current ==>|"工程解耦 + 学术补环"| Target
```

尽管起点极高，但若以**“社区愿意长期采用和扩展的优秀开源框架”**以及**“经得起最严苛审稿人推敲并产生高被引影响力的优秀学术研究”**为标尺，CfuGym 目前正处于从 **“作者自己的精密实验台”** 迈向 **“公共科学基础设施与完备学术体系”** 的临界点上。

---

## 一、 距离成为一个“优秀的开源框架”，还缺少什么？

优秀的开源框架（如 Gymnasium、SWE-bench、CFU-Playground、Chipyard）有三个共同特征：**定位边界极其清晰、外部用户 15 分钟内能跑通第一个闭环、第三方无需修改核心代码即可接入自己的模型/硬件/负载**。对照这一标准，CfuGym 存在以下 **5 个结构性缺口**：

### 1. 概念与架构解耦：目前更像 `CfuAgent`，而非真正的 `CfuGym`
* **现状痛点**：项目名为 **CfuGym**，但当前代码将 **“评测环境（Environment / Harness）”** 与 **“特定求解器（LangGraph 19 节点多阶段 Agent）”** 深度耦合在 `agents/cfu_design_agent/` 内部。如果一位外部研究者想评测 Claude Code、OpenHands、SWE-agent，或者用自己微调的开源模型接入强化学习（RL）训练循环，很难在不拆解整个状态图的情况下只把 CfuGym 当作一个纯粹的交互式软硬件评测环境来调用。
* **缺失拼图**：
  * **Environment-First 协议抽离**：将 `Workload 准备`、`隔离沙箱管理`、`编译/仿真/综合执行`、`语义 Oracle 判定`、`防作弊完整性校验` 与 `PPA 度量归档` 抽离为独立的 **`cfugym-env` 标准接口**（例如 Python SDK 的 `env.reset(workload) / env.step(action) / env.evaluate(submission)` 以及标准 MCP Server 封装）。
  * **Reference Agent 降耦合**：现有的 LangGraph 多阶段契约驱动 Agent 应当作为运行在该标准协议之上的**官方旗舰基线（Official Reference Agent）**。一旦完成这一拆分，CfuGym 的受众将从“复用你这套 Agent 的人”瞬间扩大十倍到“所有做代码生成、架构探索、EDA Agent 与大模型评测的团队”。

### 2. 仓库形态与身份净化：从“项目混合体”到清晰的模块化分层
* **现状痛点**：
  * **多代资产混杂**：仓库同时承载了 VexiiRiscv 上游分支、MiCo/BitNet 专项加速器与探索脚本（`tools/bncfu_*`）、CfuGym 框架本体，工作区还常驻生成的巨型 `MiCoSoc.v`、`soc.h` 等产物。
  * **门面文档断层**：根目录 `README.md` 仍保留了大量上游 VexiiRiscv 与 MiCo 插件说明，新访客无法在第一屏看懂 CfuGym 的核心架构与价值主张；而 `agents/README.md` 高达 1,580 余行（>140 KB），更像按时间追加的“内部补丁与防御规则宪章”，缺少面向不同角色的分层导览。
* **缺失拼图**：
  * **清晰的模块边界**：在目录与包结构上明确区分 `Platform / SoC Substrate`（硬件底座）、`CfuGym Harness & Benchmarks`（评测核心）、`Agents`（参考智能体）、以及 `Examples / Showcases`（将手写 MiCo / BNCFU 重构为官方示范案例与人工基线参照）。
  * **四层文档金字塔**：
    1. *Landing README*：一张架构全景图 + 核心理念 + 5 分钟极速体验命令；
    2. *Tutorials*：从零走通一个自定义 CFU（含手动编写与 Agent 自动生成两条路径）；
    3. *Developer Guides*：如何新增一个 Benchmark Suite、如何接入新的 LLM/Agent、如何扩展硬件接口；
    4. *Architecture & Design Specs*：将现有的长篇 `agents/README.md` 拆分为契约规范、门禁状态机、安全策略等独立专题参考。

### 3. “零摩擦”开箱体验、标准包化与自动化 CI
* **现状痛点**：跨栈软硬件协同项目的最大劝退点是**工具链安装地狱**（JDK + sbt + SpinalHDL 源码插件 + Verilator + RVLS/Spike + RISC-V GCC + Clang/LLVM 14 + Yosys + Python 环境，外加商业 license 的 Vivado）。当前仓库：
  * **缺少现代 Python 包声明**：没有根级或 `agents/` 级的 `pyproject.toml`、锁定的依赖清单（如 `uv.lock` / `environment.yml`）及统一的 CLI 入口（如 `cfugym` 命令）；
  * **容器镜像滞后**：`docker/Dockerfile` 仍是上游 VexiiRiscv 的图形桌面旧镜像，未集成 CfuGym 的 Python/Clang/Yosys 开源闭环；
  * **CI 覆盖盲区**：`.github/workflows/` 仅保留了上游 Scala 编译，甚至没有运行 `agents/tests/` 下那套设计精良、耗时不到 30 秒的纯离线单元测试套件。
* **缺失拼图**：
  * **一键体检与标准安装**：提供 `pip install -e .` 及 `cfugym doctor` 命令，逐项检查 Java/sbt、RISC-V 工具链、Verilator、Clang、Yosys、Vivado 可用性并给出精确修复提示。
  * **全开源免 License 容器（OSS-Complete Docker / Devcontainer）**：发布预构建容器镜像（内置已预热缓存的 sbt/SpinalHDL、Verilator、RISC-V GCC、Clang 14、Yosys），确保**没有任何商业 EDA License 的高校学生或 AI 研究者也能在 5 分钟内跑通“编译 $\rightarrow$ 周期精确仿真 $\rightarrow$ Yosys 综合评估”的完整开源闭环**，将 Vivado 作为可选的高精度 FPGA Sign-off 后端。
  * **分层 GitHub Actions CI**：每次 PR 自动执行 Python 离线契约测试（秒级）+ 独立 `GenAgentCfu` RTL 生成与 Yosys 综合冒烟测试（分钟级）。

### 4. 硬件抽象层的生态包容性：突破单一 SpinalHDL 与单微架构绑定
* **现状痛点**：`AgentCfuLib.scala` 的资源与指令抽象非常优雅，但它要求设计者（或 LLM）编写 **SpinalHDL（Scala 嵌入式硬件 DSL）**。现实中，绝大多数芯片工程师、EDA 工具链和开源代码大模型的主流语料都是 **Verilog / SystemVerilog**（或 Chisel）。此外，当前系统固定在单一 CPU 配置与单一无仲裁 CFU 总线上。
* **缺失拼图**：
  * **原生 Verilog / SystemVerilog BlackBox 模式**：在 `AgentCfuBase` 中提供标准化的 Verilog BlackBox 封装模板（保持完全一致的 `CfuBus` 握手与可选内存接口），允许用户或 Agent 直接交付纯 Verilog 模块并复用全部 SoC 仿真、三方编码检查与 Vivado/Yosys PPA 流程。
  * **可配置宿主核矩阵（Host Core Sweep）**：暴露预设的宿主核微架构档位（如极简无缓存核 vs. 带 I$/D$ 的高性能核、不同内存延迟配置），让社区能研究“同一 CFU 在不同宿主微架构下的收益迁移规律”。
  * **主流扩展接口桥接**：中期提供与 CFU-Playground 标准形态或 CV-X-IF 的兼容适配说明，融入更广泛的 RISC-V 开源硬件生态。

### 5. 可观测性与社区基准生态（Run Inspector & Leaderboard）
* **现状痛点**：CfuGym 在 `agents/generated/runs/<run_id>/` 下记录了极其严密的审计日志、版本快照与哈希证据，但对人类开发者而言，阅读散落在十几个子目录中的 YAML/JSONL 门槛较高，很难一眼看清“某次迭代到底改了什么、卡在了哪条时序路径”。
* **缺失拼图**：
  * **轻量级可视化看板（`cfugym view <run_id>`）**：生成单文件静态 HTML 报告，直观串联 *Workload 热点 $\rightarrow$ ISA 契约演进 $\rightarrow$ C/RTL 关键 Diff $\rightarrow$ 门禁失败归因 $\rightarrow$ 周期与 LUT 变化轨迹*。
  * **标准化 Leaderboard 仓库**：建立公开可复现实验提交规范（附带验证指纹），吸引各大模型团队与硬件 Agent 研究者刷榜对比。

---

## 二、 距离成为一项“优秀的学术研究”，还缺少什么？

如果说“能发表”要求故事自洽、有初步实测支撑，那么**“优秀的学术研究”（具备冲击 DAC / MICRO / ISCA / ASPLOS / NeurIPS D&B 高口碑甚至最佳论文潜质的工作）**则要求：**核心假说有无可辩驳的因果实证、对反例与失败机理有定量理论解释、并且为后续研究者定义了新的问题范式**。

结合现有实验表现与论文脉络，当前在学术深度上还缺少以下 **6 块关键拼图**：

### 1. 核心论点（Thesis #1）的正面交锋实证：“跨越 IR 语义鸿沟”需要直接对决
* **核心缺口**：研究最惊艳的理论切入点是——*“编译器 IR 自动扩展受限于源码表层运算，无法识别被高级语言抹平的领域语义（如打包低位宽算术、查表有限域运算），而拥有契约定义权的 LLM 可以重构数据表示与硬件原语”*。然而，当前主实验集中在标准 **Embench-IoT** 上：
  1. Embench 中大量负载并非典型的“IR 语义丢失”场景；而仓库中专门为此设计的黄金测试集 **`benchmarks/custom/`**（涵盖 `gf-erasure`、`median3x3`、`varint-delta`、`popcount-hamming`、`bitnet-ternary`、`ntt` 六类语义丢失机制）尚未成为主实验的定量主角。
  2. 缺少**同平台对照基线（Baselines）**：既缺少与基于 IR/模式匹配的自动指令生成方法（或现代编译器自动向量化/内联汇编优化）的正面对比，也尚未充分利用仓库自身已有的**人类专家手写加速器（MiCo、BitNetCfu / BNCFUv2、VpuCfu）**作为 Upper-Bound 参照。
* **学术补强路径**：
  * **打透“语义鸿沟套件（Semantic-Loss Suite）”**：将 `benchmarks/custom/` 6 个负载纳入正式评测矩阵，逐类展示 IR 视角看到的局部控制流/查表 vs. Agent 综合出的代数/流式数据通路。
  * **建立三方黄金标尺（Compiler Baseline vs. CfuGym Agent vs. Human Expert RTL）**：在仓库现成的混合精度/BitNet 负载上，同核同频对比纯软件编译优化、Agent 自主设计的 CFU 与人类专家手写的 `BitNetCfu` 的周期与 LUT/DSP 效率。哪怕 Agent 达到人类专家 60%–80% 的 PPA 效率而设计耗时从数周缩短至半小时，也将是极具震撼力的实证结论。

### 2. 验证完备性与“规范博弈（Specification Gaming）”的系统性科学化
* **核心缺口**：软硬件协同设计天然放大了智能体的“钻空子”空间——当模型同时控制 C 侧调用逻辑与硬件行为，而 Benchmark 只在**单一编译期固定输入**上检查弱标量返回值时，极易产生**过拟合特定输入形状/数值、利用全局符号捷径、甚至删减未受检计算分支**的“伪加速”（如早期审计发现的 `aha-mont64` 100× 无效高加速个案，以及 `embench_benchmark_robustness_review.md` 梳理的各 Tier 松弛度）。目前虽然做了隐藏 `verify_benchmark` 函数体和局部补丁（如 `huffbench`），但尚未形成统一的负载级完备验证机制。
* **学术补强路径（化“防守补丁”为“核心学术贡献”）**：
  * **全面落地 Held-Out 多输入全状态语义差分 Oracle**：在评测阶段注入智能体不可见的运行时多组随机/边界测试向量，对比完整语义输出摘要而非单一返回值，并强制校验**动态退役自定义指令数（Retired CFU Ops）与消除的标量动态指令数的物理自洽性**。
  * **首次量化软硬件协同中的 False Positive Rate (FPR) 阶梯**：像 RTL 验证工作量化测试台假阳性一样，系统测量并报告在 *朴素单输入验证 $\rightarrow$ 静态完整性检查 $\rightarrow$ 指令级 Conformance $\rightarrow$ 多输入全状态语义 Oracle* 四道防线下，有多大比例的“看似通过的设计”实际上存在语义退化或输入特化。这会成为所有后续 Agentic HW/SW Co-Design 论文必须引用的方法论基石。

### 3. 机制有效性的因果闭环：消融实验（Ablation）与多随机种子统计检验
* **核心缺口**：系统精心构建了契约中心化（M2）、分级早停与定向修复梯子（M3）、静态 LLVM IR 特征提示与 Conformance 校验等多个模块，但目前实验主要处于“全开模式单次运行（$R=1$）”状态。审稿人必然追问：
  * *“如果没有显式 YAML 契约（`--no-isa-contract`），让强模型直接一起写 C 和 Scala，成功率到底会掉多少？”*
  * *“分级验证梯子究竟省下了多少 EDA/仿真算力墙钟时间？”*
  * *“单次采样 $R=1$ 在温度 $T=1.0$ 下的方差有多大？”*
* **学术补强路径**：
  * 在分层抽样的代表性负载子集（如 6–8 个覆盖算术密集、访存密集、控制密集与语义丢失的负载 × 2–3 个代表模型 × $R \ge 3$ 独立重复）上完成严格的 **消融对照矩阵**：
    * `- ISA Contract`（检验软硬件接口错位率与后期返工代价）；
    * `- Conformance Gate`（检验硬件缺陷逃逸到全系统仿真的比例）；
    * `- Staged Fail-Fast / Cost Wall`（对比每获得一个有效设计所消耗的平均仿真/Vivado 分钟数）；
    * `- Static IR / Profile Evidence`（检验热点定位偏差与无效加速比例）。

### 4. 攻克头号失败机理（46% `sim_speedup_floor`）：引入解析代价模型与“理性弃权”
* **核心缺口**：现有实验揭示了一个极具学术价值的反直觉现象——在完善的契约与语法门禁保护下，早期编译/编码错误几乎清零，**79% 的失败集中在最终仿真，且其中近一半（46%）是“功能完全正确，但没有变快甚至变慢”（如 `picojpeg` 上的 0.96× 与 1.02×）**。这说明当前智能体擅长“把一段逻辑搬进硬件”，却缺乏**微架构级接口开销直觉（Microarchitectural Cost Awareness）**：它忽视了 CPU 流水线停顿、`CfuBus` 请求-响应往返开销、寄存器拼包/拆包指令以及内存同步代价。
* **学术补强路径**：
  * **契约阶段的解析性能门槛模型（Pre-RTL Analytical Profitability Model）**：将 Roofline 与指令粒度摊销形式化为可计算的静态门限。在生成 RTL 之前，结合 Profile 测得的调用频次 $N_{\text{call}}$ 与被替换基本块的动态周期基线 $C_{\text{base}}$，估算总线传输开销下界 $C_{\text{overhead}}$；若理论最大加速上界无法跨过阈值，直接打回契约层要求**粗化指令粒度（引入 CFU 内部状态驻留 / 批量处理）**。
  * **研究“何时不该加速（Principled Abstention）”**：对于指针追逐、强分支控制流主导的负载（如 `nsichneu`、`statemate`），真正的架构专家会判定“不适合紧耦合无缓存 CFU 加速”。设计并评测智能体识别负收益负载并主动 `ABSTAIN` 的准确率，将讨论从单纯刷高 Pass@k 升维到真实的**体系结构决策智能**。

### 5. 从“单点达标”走向“时序闭合的端到端延迟与多轮 PPA Pareto 演化”
* **核心缺口**：
  1. **真实时间度量（Wall-Clock Latency vs. Cycle Count）**：在硬件加速中，塞入庞大的组合逻辑 CFU 可能大幅减少周期数，但同时恶化关键路径、拉低最高工作频率 $F_{\max}$（或刚好卡在 100 MHz 约束边缘）。学术上最严谨的性能指标应当同时报告周期加速比与考虑时序裕量后的 **有效时间加速比（$\text{Cycles}_{\text{ref}}/F_{\max,\text{ref}}$ vs. $\text{Cycles}_{\text{cfu}}/F_{\max,\text{cfu}}$）** 及能耗效率。
  2. **多目标设计空间探索（DSE）深度不足**：实验已观察到不同模型在同一负载（如 `matmult-int`）上实现了几乎相同的 ~12× 周期加速，但面积相差 **5.2 倍**（片上存储流式架构 1,037 LUT vs. 全寄存器堆驻留架构 5,447 LUT）。目前 `--loop` 闭环优化才刚起步，尚未系统展示智能体在显式面积/资源约束下主动重构微架构推演 Pareto 前沿的能力。
* **学术补强路径**：
  * 设计 **Constrained Optimization 实验协议**（例如给定严格的面积上限如 $\le 1500$ LUT 或禁用 DSP，要求迭代多轮最大化吞吐；或给定加速目标最小化面积），用 **Pareto Hypervolume（超体积）随迭代轮次的增长曲线** 证明多轮反馈架构探索的价值，而非停留在 `max-iters` 首次碰线即止的修复模式。

### 6. 从“零样本调用评测”走向“可验证轨迹驱动的模型能力内化”
* **核心缺口**：当前工作完全依赖商业闭源或通用大模型 API 在推理期（Test-Time Compute）通过复杂脚手架完成任务，单次运行消耗数百万 Token，而通用模型本身并未从历史软硬件协同失败中学到持久的体系结构直觉。
* **学术补强路径（通往 MLSys / NeurIPS 的桥梁）**：
  * CfuGym 的分级验证梯子天然是一个**高保真、多粒度过程奖励提供器（Process Reward / Verifier Oracle）**。利用框架积累的完整验证轨迹（含失败诊断-修复配对、低收益契约重构配对），哪怕在一个中等规模开源模型（如 14B/32B）上验证 **Verifier-Guided Fine-Tuning / RL（SFT / DPO / GRPO）** 能显著降低接口错位率与负加速比例，都将把整项研究的学术高度从“精巧的 Agent 工作流与基准”推向“软硬件协同领域大模型的闭环学习基础设施”。

---

## 三、 全景对比矩阵与分阶段行动路线图（Actionable Roadmap）

为了避免战线过长，建议按照**“近期补齐学术硬证据 $\rightarrow$ 中期完成开源平台解耦 $\rightarrow$ 远期拓展多目标学习生态”**三个阶段推进：

| 阶段 | 核心目标 | 面向【优秀学术研究】的关键动作 | 面向【优秀开源框架】的关键动作 |
| :--- | :--- | :--- | :--- |
| **Phase 1：近期攻坚**<br>*(夯实论文无懈可击的证据链)* | 堵住审稿核心质疑，形成强因果闭环 | 1. 跑通 **`benchmarks/custom/` 6 类语义鸿沟负载**，补齐与人类手写 CFU（如 BNCFU/MiCo）及纯编译器优化的黄金对比。<br>2. 在代表性子集上完成 **$R \ge 3$ 重复采样与核心机制消融矩阵**（`-contract`, `-conformance`, `-ladder`）。<br>3. 落地高风险负载的**多输入全状态差分验证 + Retired CFU 指令数动态校验**，量化 FPR 下降。 | 1. 清理根级生成物残留，新增 **`pyproject.toml`** 与锁定的环境配置。<br>2. 将 30 秒离线测试套件接入 **GitHub Actions CI**。<br>3. 重写根 `README.md`，提供清晰架构图与一步式命令导引。 |
| **Phase 2：中期跃迁**<br>*(v0.1 正式开源发布)* | 拆解耦合，降低外部团队接入与复现门槛 | 1. 在契约阶段引入**解析接口开销门限模型**，系统解决 46% `sim_speedup_floor` 低效加速瓶颈，并评估 `ABSTAIN` 决策能力。<br>2. 开展跨负载 **`--loop` 多轮面积-性能约束 Pareto 探索实验**。 | 1. **抽离 Agent 无关的 `CfuGym Env API`**，将现有 LangGraph 流程重构为内置 `Reference Agent`。<br>2. 发布预装 Verilator + RISC-V GCC + Clang + Yosys 的**免商业 License 全开源 Docker 镜像**。<br>3. 增加 **Verilog BlackBox CFU 模式**支持与单页 HTML **Run Inspector**。 |
| **Phase 3：远期引领**<br>*(下一代旗舰研究与社区标准)* | 建立跨核、跨接口生态与领域模型训练闭环 | 1. 构建并开源 **CfuGym Verified Trajectories 数据集**，探索基于门禁反馈的软硬件协同强化学习（RLVR）。<br>2. 探索多核/带缓存层次/多加速器共享仲裁下的**应用级全栈协同设计**（如完整端侧 LLaMA / 视觉流水线多算子联合定制）。 | 1. 支持多宿主核配置矩阵与外部接口标准（如 CFU-Playground / CV-X-IF 桥接）。<br>2. 上线公开的 **CfuGym Community Leaderboard**，举办软硬件协同 Agent 挑战赛。 |

---

## 四、 一句话总结

* **从开源视角看**：CfuGym 最需要跨越的一步是**“去私有化与去耦合”**——把精妙但紧耦合的内部实验脚本，提炼成**零商业依赖即可跑通、支持原生 Verilog 与任意外部 Agent 接入的标准化评测环境（True Gym, Not Just One Agent）**。
* **从学术视角看**：CfuGym 已经漂亮地回答了**“如何用契约和分级门禁让 LLM 跨软硬件边界写出不出错的设计”**；接下来决定它能否成为经典之作的关键，在于进一步回答**“如何严密证明加速收益的语义普适性（Anti-Shortcut Oracle）、如何在动工前算清系统级微架构开销账（Cost-Aware Co-Design），以及如何实证它确实跨越了传统编译器 IR 无法逾越的语义鸿沟”**。
