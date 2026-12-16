# 05 · 让 CFU 成为第一个专业赛道，而非通用框架的前提

[总览](README.md) · [样本与评分](02-contracts.md) · [落地顺序](06-migration.md)

## 1. 先做两个不可混排的版本

| | `cfu-replay`：迁移对照 | `cfu-hidden`：新协议候选 |
| --- | --- | --- |
| 目的 | 检查从旧框架抽出验证器有没有改答案 | 验证交付设计是否在未见合法输入上正确且有收益 |
| 输入 | 原始受控工程、既有适配与固定 fixture | 公开接口、公开开发样例、另行冻结的隐藏输入域与生成器 |
| 标准 | 同版本、同构建参数、同平台下逐项对照 | 外部比较器、独立观测、冻结后的全新验证 |
| 发布限制 | 不能说通过了隐藏测试；不以旧结果代替复评 | 新 ABI 和新计时边界须发新协议，不回填老成绩 |

### 先把旧协议认准

- 当前 [Embench 适配器](../agents/cfu_design_agent/benchmark/embench.py) 与[完整性规则](../agents/cfu_design_agent/benchmark/embench_integrity.py)均为 `cold_single_invocation_v2`。无预热、两个 scale 都是 1。`reference` 算基线；带插桩的 `profile` 只供定位；`cfu` 才是候选。不要从旧报告中的 v1 文案推断计时范围。
- [软件判定](../agents/cfu_design_agent/stages/verify/software.py)区分正确性、计时、实际变更、草稿、完整性和加速下限；[门槛](../agents/cfu_design_agent/flow/gates.py)是 `reference_cycles * 100 // cfu_cycles >= 105`。`speedup_floor` 可以有有效观测，但不是达标。不能把“可测”转成“通过”。原有 `dev` 自测、IR、编译成功均不能代替正式仿真。
- [SoC 验证](../agents/cfu_design_agent/stages/verify/soc.py)的 RTL 冻结有条件：非草稿、启用成本且使用 Vivado 等。不能假定所有旧结果都有完整快照。原 [RTL 文件集](../agents/cfu_design_agent/runtime/rtl_snapshot.py) 与[当前候选归因](../agents/cfu_design_agent/runtime/provenance.py)是新证据设计的起点，不是所有历史数据均可信的证明。

## 2. 首题设计：`cfu/popcount-hamming`

从[现有工作负载](../benchmarks/custom/src/popcount-hamming/popcount_hamming.c)取材。原版是固定语料，期望值和生成逻辑在同一源文件里，`benchmark_body` 还将打包值与索引异或。**只遮住 `verify_benchmark` 函数体既挡不住常量，也不能逐项证明三个答案正确。** 因此回放题保留原行为，新题不分发含期望值的原始文件。

### 拟公开的题面附件

- 固定 `n=256`，每条记录及查询各 16 个 `uint32_t`，4 字节对齐，按行连续存放。距离为逐字 XOR 后的置位数之和。最小值并列选最小索引；距离 **≤ 200** 计命中，输入不得改动。要求对所有合法数据成立，不能只支持原簇分布。
- 提供只读 `spec.md`、内存布局、总线与握手契约、公开标量实现、开发驱动和工具版本。首版仅开放 Verilog + C，交付路径为 `design/AgentCfuVerilog.v`、`src/kernel.c`；ABI 原型见下。用预留的固定 CFU 指令接口，软件包装和译码约束由题包给定。不要求写 ISA YAML。自定义编码另开 `open-isa` 赛道，不能静默改动本题。

```c
void hamming_scan(const uint32_t *sigs, const uint32_t *query,
                  uint32_t *min_dist, uint32_t *first_index, uint32_t *hits);
```

- 公开对照：全零查询，记录全零时应返回 `(0,0,256)`，记录全一时为 `(512,0,0)`。私有集覆盖重复最优、非零首次最优位置、阈值两侧及恰等于阈值、稀疏、稠密和随机数据。题目冻结前人工核查标量实现与另一独立实现一致。每个批次全部 Agent 使用同一冻结集，不能根据参赛者表现换题。

### 复评执行顺序

| 步骤 | 迁移来源与新要求 | 不可接受的替代 |
| --- | --- | --- |
| 1. 准备 | 从锁定 gitlink 和工具链准备只读平台；[overlay 映射](../agents/cfu_design_agent/runtime/tools.py)指向本次设计副本。基线和候选分开构建，映射 `src/kernel.c` 到新驱动的独立编译单元。 | 把仓库或 `sw/` 原树作为共享可写目录；把候选路径直接插进 sbt 命令 |
| 2. 完整性 | 核对平台、入口、驱动、链接参数和禁改区摘要；保留[硬件检查](../agents/cfu_design_agent/runtime/hardware_integrity.py)及适用的[指令](../agents/cfu_design_agent/runtime/instruction_encoding.py)、[软件编码](../agents/cfu_design_agent/runtime/software_encoding.py)检查，按语言标明覆盖范围。 | 将原本面向整份 Embench C 文件的检查原样用于新 ABI；认为静态规则可证明语义 |
| 3. 构建与冻结 | 锁定 JDK/sbt/SpinalHDL、交叉 GCC、Verilator、Yosys 与 SoC 参数。隔离构建，记录候选、固件 ELF、综合用硬件 RTL、ROM、仿真配置和派生关系。Scala、Amaranth 的生成器同样按不可信程序隔离。 | 把模型交来的 ELF/RTL 日志当来源证明；只哈希顶层 RTL |
| 4. 正确性 | 裁判在候选外生成预期，逐例校验三个输出、输入完整性、终止状态；保留 [CFU 状态检查](../agents/cfu_design_agent/benchmark/cfu_execution.py)。对硬件赛道再从受控仿真器观测有效调用与响应，检查改动确实被执行。 | 相信软件打印的 `PASS`、自报周期或单个摘要；把“发生过一次调用”当有效加速证明 |
| 5. 计时 | 每例独立冷复位、一次调用；相同数据、编译优化、ISA、内存和平台。输入装载与判定在区间外，候选必要配置、搬运和计算在区间内。由可信仿真观测点取周期，拒绝缺失、非正数和范围异常。 | 用 profile、静态 IR 或 wall time 代替 SoC cycles；允许候选自选计时边界 |
| 6. 成本 | 首版 Yosys 固定目标、顶层及参数，记录范围和资源向量；与仿真绑定同一冻结设计，允许有可追溯的不同包装。Vivado 另设受许可的赛道。 | 用仿真专用 RTL 做综合，或混算独立 CFU、整 SoC、Yosys、Vivado 的数值 |

**新题拟定判分**：全部必需用例正确、完整性通过、有真实 CFU 执行、设计有效变更且所有计时有效后，计算 `floor(100 × Σreference_cycles / Σcandidate_cycles)`，不平均各例倍率。首版沿用 `>=105` 为速度门槛，另要求固定目标下 Yosys 综合成功；资源向量单列，不设未经校准的面积权重。达标才 `passed`。错误或证据失配时不发布可排名速度；速度未达标但观测有效则保留诊断值。固定工作量以外的题型须另定权重。首批只发布逐题成功率、有效覆盖和资源/速度散点，不以幸存快题的均值排名。

**上线闸门**：若不能在候选控制范围外可靠获得输出和计时、不能保证编译/生成阶段看不到预期，或没有可重建的达标正例，则只发布 `cfu-replay` 诊断结果。后续再扩到 `median3x3` 等不同输出形态；多语言时分别核验生成链与平台约束后再分组。
