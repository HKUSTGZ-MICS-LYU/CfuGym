# CfuGym Benchmark Profile 合理性核查与治理策划

> 适用范围：仓库内全部 25 个 Embench 接口 benchmark（`benchmarks/custom/src/` 全部 6 项 + `benchmarks/embench-iot/src/` 全部 19 项），以及编译、计时、Profiling 与面积预算链路。
>
> 与已有文档的分工：[embench_semantic_validation_plan.md](embench_semantic_validation_plan.md) 解决**语义正确性与抗作弊（anti-shortcut）**；本文解决**性能测量合理性、Profile 归因失真与公平加速比评估（profile fairness & harness isolation）**。

---

## 1. 背景：从 `ntt` 86.15× 案例暴露出的测量失真

在最新 `--loop` + `--hw-lang verilog` 的 `ntt` 运行（`20261129-080517-475885-ff257b3b`）中，Agent 在 4 轮内将 `ntt` 从 `1,104,577` cycles 压缩到 `12,821` cycles（**86.15×**），且通过了完整的软件 `verify_benchmark()` 与 Vivado 100 MHz Post-Route 时序收敛。

核查源码与硬件后确认**该结果无功能作弊**，但暴露了 4 个会导致“加速比虚高或归因失真”的系统性问题：

1. **校验哈希污染计时区**：Agent 新增了第二条自定义指令 `cfu_digest512`，将本应属于验证外壳的 FNV-1a `output_digest()` 也做进了硬件。
2. **重置/拷贝混入计时区**：`ntt.c` 在计时区内执行 `memcpy(work, polys, 4096)`，CFU 通过 `src -> scratchpad -> dst` 的 DMA 传输顺带消除了这份本不属于算法的内存拷贝。
3. **标量 Baseline 人为偏弱**：`sw/MiCo-Lib/targets/vexii_soc.mk` 全局强制开启 **`-fno-inline`**，且部分 benchmark（如 `ntt` 的 `% 3329` 除法、`median3x3` 的插入排序）采用未优化的朴素 C 写法，使标量侧额外承担了大量函数调用与除法开销。
4. **面积预算过宽且未与效率挂钩**：当前仅有 Yosys `100,000 generic cells` 的粗粒度上限，且 `--loop` 默认单目标追求 `performance`。该设计最终生成了占全 SoC **80.8% LUT（11,676 LUT，约为 CPU 的 4 倍）** 的粗粒度 DMA 协处理器，直接拿其加速比对标轻量级 CFU/ISAX 缺乏面积公平性。

---

## 2. 全量 25 个 Benchmark 核查结果

### 2.1 Custom Benchmarks（`benchmarks/custom/src/`，全部 6 项）

**最突出的共性问题：全部 6 个 custom benchmark 都把 FNV-1a 校验哈希（`*_digest()` / `fnv1a()`）放在了 `benchmark_body()` 计时区内部，然后在计时区外的 `verify_benchmark()` 中又调用了一次。**

| Benchmark | 计时区内的非核心/外壳工作 | Baseline 算法/编译弱点 | 风险等级 | 说明 |
|---|---|---|---|---|
| **popcount-hamming** | `signature_digest()` 对 **16,384 B 只读输入数组 `signatures`** 跑 FNV-1a（65,536 次字节迭代） | `-fno-inline`；查表 `pop8[]` 而非 SWAR popcount | **极高** | 计时区内对**只读输入**做 16 KB FNV-1a 的开销甚至可反超核心 `hamming_scan()`；任何加速/缓存 `signature_digest` 的方案都会产生严重虚高加速比 |
| **varint-delta** | `samples_digest()` 对 **16,384 B 输出数组 `samples`** 跑 FNV-1a（经 `digest_word()` 调用，受 `-fno-inline` 放大） | `-fno-inline` 禁止 `digest_word` 内联 | **高** | `samples_digest()` 占计时区大头，且每字 4 字节 FNV-1a 极易被 Agent 做成顺手硬件指令 |
| **ntt** | `memcpy(work, polys, 4096)` + `output_digest(&work[0][0])`（4,096 B FNV-1a） | 内层 3 次 `% 3329` 取模（未用 Barrett/Montgomery）；`-fno-inline` | **高** | 本次 86.15× 的直接来源：融合 `memcpy` + 硬件化 `cfu_digest512` + 消除 `% 3329` 除法 |
| **median3x3** | `frame_digest()`（2,048 B FNV-1a） | `median9()` 用插入排序且受 `-fno-inline` 影响（每像素一次函数调用，共 1,860 次/帧） | **中高** | `-fno-inline` 对逐像素调用 `median9()` 惩罚极大，标量 baseline 被显著拖慢 |
| **gf-erasure** | `fnv1a()` 对 `parity_shards` + `recovered`（1,536 B）哈希；每次 rep 重构 `survivors`/`m` 并调用 `gf_invert_matrix` | `gf_mul()`/`gf_inv()` 虽标 `static inline`，但全局 `-fno-inline` 强制不内联（内层循环每次乘都发生函数调用！） | **中高** | `-fno-inline` 导致 `ec_encode_region` 内层循环数万次 `gf_mul` 全部退化为真实函数调用 |
| **bitnet-ternary** | `output_digest()`（512 B FNV-1a） | `sat8()` 受 `-fno-inline` 影响；朴素 2-bit 解包循环 | **中** | 512 B digest 占比相对较小，但仍属于计时区污染 |

> **关键发现**：`sw/MiCo-Lib/targets/vexii_soc.mk:70` 的 **`CFLAGS += -fno-inline`** 会覆盖 `static inline`（GCC 在 `-fno-inline` 下不会内联未带 `always_inline` 的 `static inline` 函数！）。这直接导致 `gf-erasure` 的 `gf_mul`、`median3x3` 的 `median9`、`bitnet-ternary` 的 `sat8`、`varint-delta` 的 `digest_word` 在标量 baseline 中全部产生海量无谓的 `jal/ret` 函数调用开销。

---

### 2.2 Embench-IoT Benchmarks（`benchmarks/embench-iot/src/`，全部 19 项）

`benchmarks/embench-iot` 是只读上游 submodule，按计时区（`benchmark_body`）污染程度分为三类：

| 分类 | Benchmark（数量） | 计时区内的污染/干扰项 | 对 Profile 与加速比的影响 |
|---|---|---|---|
| **A. 计时区含堆重置 / 数据构造 / 大块拷贝** | `huffbench`, `matmult-int`, `md5sum`, `qrduino`, `tarfind`, `ud`, `crc32`（**7 项**） | `huffbench`/`md5sum`/`qrduino`/`tarfind` 在每次迭代内调用 `init_heap_beebs()`；`md5sum` 循环构造 `msg[i]=i`；`tarfind` 现场构造整个归档文件；`matmult-int` 做 2 次矩阵 `memcpy`；`ud` 含 `Init loop`；`crc32` 含 `srand_beebs` + PRNG 流生成 | Agent 若将 `memcpy`/初始化与计算融合进 DMA CFU，或优化了非核心的归档/数据构造代码，会获得超出真实算子的加速比；反之若只加速核心算子，Amdahl 定律又会被这些外壳工作压低上限 |
| **B. 计时区含 `memset` / 多阶段混合** | `nettle-sha256`, `statemate`, `sglib-combined`, `wikisort`, `edn`（**5 项**） | `nettle-sha256`/`statemate` 每次迭代 `memset` 清零；`edn`/`sglib-combined`/`wikisort` 在单次 `benchmark_body` 内串行执行多个子算法或 9 类测试序列 | 单一 `benchmark()` 总周期无法定位具体子 kernel 加速贡献，且全局 `-fno-inline` 放大了 `wikisort`/`sglib-combined` 等细粒度回调/比较函数开销 |
| **C. 计时区相对干净的纯计算核** | `aha-mont64`, `depthconv`, `nettle-aes`, `nsichneu`, `picojpeg`, `slre`, `xgboost`（**7 项**） | 基本只包含目标计算（注：`xgboost` 循环变量为 `volatile size_t i`，轻微抑制循环优化；`aha-mont64` 使用 `volatile uint64 rinv, mprime`） | 计时最干净，但仍受全局 `-fno-inline` 影响（如 `depthconv` / `nettle-aes` / `picojpeg` 内部小辅助函数） |

---

### 2.3 框架与工具链级共性问题

1. **全局 `-fno-inline` 污染所有 Benchmark Baseline**：
   - 位于 [sw/MiCo-Lib/targets/vexii_soc.mk:70](file:///home/jzj/work/CfuGym/sw/MiCo-Lib/targets/vexii_soc.mk#L70)（`CFLAGS += -fno-inline`）。
   - 该标志原本可能用于便于 MiCo-Lib 早期函数级 profiling，但用在 Embench/Custom 的 `reference` 构建中会严重拖慢标量 C（尤其 `gf_mul`、`median9`、`sat8`、Embench 内部小 helper），导致标量 baseline 远低于正常 `-O3` 水平。
2. **计时粒度只有最外层 `benchmark()`**：
   - [benchmarks/embench-iot/support/main.c:29-31](file:///home/jzj/work/CfuGym/benchmarks/embench-iot/support/main.c#L29-L31) 仅在 `benchmark()` 前后调用 `start_trigger()` / `stop_trigger()`。
   - `reference` 与 `cfu` 均只报告总周期，没有区分 **Pure-Kernel 周期** 与 **Harness（拷贝/重置/摘要）周期**。
3. **无“禁止加速 Harness”的约束与审计**：
   - [embench_integrity.py](file:///home/jzj/work/CfuGym/agents/cfu_design_agent/benchmark/embench_integrity.py) 冻结了 `benchmark/warm_caches/initialise_benchmark/verify_benchmark` 四个入口函数，但 **`benchmark_body` 可自由编辑**。因此 Agent 可以合法地把 `benchmark_body` 里的 `output_digest()` / `frame_digest()` / `samples_digest()` 替换成自定义硬件指令（如 `cfu_digest512`）。
4. **面积预算过于宽松且缺少效率维度**：
   - [cost_budget.py](file:///home/jzj/work/CfuGym/agents/cfu_design_agent/runtime/cost_budget.py) 仅设置 `DEFAULT_MAX_CELLS = 100_000`（Yosys generic cells），Vivado 侧无硬性 LUT/FF/DSP 上限；`--loop` 默认按纯 `performance` 选最优，天然鼓励 Agent 建出比 CPU 大 4 倍的整任务 DMA 协处理器。

---

## 3. 分层改进策划方案

遵循最小侵入、可向后对比、先解决最大失真源的原则，分为 **P0 / P1 / P2** 三个阶段实施。

### P0：立即消除最大失真源（Custom 净化 + 编译标志修复）

#### 1. 净化全部 6 个 Custom Benchmark 的计时区
修改 `benchmarks/custom/src/*/*.c`（均为仓库自有代码，无 submodule 限制）：
- **将全部 `*_digest()` / `fnv1a()` 移出 `benchmark_body()`，仅保留在 `verify_benchmark()` 中执行**：
  - `benchmark_body()` 计算完成后直接返回 `0`（或核心算子本身产生的标量，如 `popcount-hamming` 返回 `packed ^ best`，不再异或 `signature_digest()`）。
  - `verify_benchmark(int res)` 仍对完整输出缓冲区（如 `work[][]`、`out[][]`、`img_out[][]`、`samples[][]`、`parity_shards` + `recovered`、`signatures` 防篡改校验）计算 FNV-1a 并与 `EXPECTED_RESULT` 比对。
  - **效果**：彻底杜绝 Agent 把校验哈希做进硬件指令（如 `cfu_digest512`），同时消除 `popcount-hamming` 和 `varint-delta` 中 16 KB FNV-1a 喧宾夺主的问题。
- **隔离 `ntt` 的 `memcpy(work, polys, ...)`**：
  - 方案 A（推荐）：在 `initialise_benchmark()` 中初始化 `work`（或每次仅 `LOCAL_SCALE_FACTOR=1` 冷运行一次，本来 `cold_single_invocation_v1` 已关闭 warmup 且 `rep=1`，无需在 `benchmark_body` 内再 `memcpy` 一份 `polys -> work`）；若需保留多 rep，将 `memcpy` 放在非计时区或在 `ntt_256` 明确定义为 out-of-place `ntt_256(const uint16_t *in, uint16_t *out)`，避免 baseline 多付一次 `memcpy` 而 CFU 免费吞掉。
- **同步更新 `EXPECTED_RESULT`**：`verify_benchmark` 对缓冲区计算摘要的期望值不变，仅解除 `benchmark()` 返回值对摘要的绑定（或改由 `verify_benchmark` 直接校验全缓冲区摘要）。

#### 2. 修复编译标志中的全局 `-fno-inline`
- 在 `agents/cfu_design_agent/benchmark/embench.py` 生成的 `make` 命令中（`EXTRA_CFLAGS` 之后或 `vexii_soc.mk` 中通过 `ALLOW_INLINE=1` 开关）：
  - **去掉 `reference` 和 `cfu` 构建中的 `-fno-inline`**（仅在 `profile` 插桩构建或需要保留观察点的函数上按需使用 `__attribute__((noinline))`）。
  - 保留 `start_trigger`、`stop_trigger`、`benchmark_body` 及核心被测函数的 `__attribute__((noinline))`，保证计时边界不被编译器跨边界重排。
- **效果**：恢复真实 `-O3` 标量性能，`gf_mul`、`median9`、`sat8` 及 Embench 内部小 helper 不再承受虚假的函数调用惩罚。

---

### P1：框架级 Profile 合理性与归因能力升级

#### 3. 引入双层计时（End-to-End vs Pure-Kernel）
针对 `embench-iot`（不可直接改源码，但支持 harness patcher）与 `custom`：
- 在 [sw/embench/boardsupport.c](file:///home/jzj/work/CfuGym/sw/embench/boardsupport.c) 与 `embench_obs.h` 中增加极轻量（无 `strcmp`、仅 2 条 `rdcycle`）的 kernel 区间累加宏：
  ```c
  CFU_KERNEL_BEGIN();
  /* 仅包裹核心算子调用 */
  CFU_KERNEL_END();
  ```
- 在 `stop_trigger()` 中同时输出：
  ```text
  CFU_AGENT_PROFILE <name>=<e2e_cycles>
  CFU_AGENT_KERNEL_PROFILE <name>=<kernel_cycles>
  ```
- 对 `embench-iot` 中 7 个含堆初始化/拷贝/数据构造的 benchmark（`huffbench`, `matmult-int`, `md5sum`, `qrduino`, `tarfind`, `ud`, `crc32`），通过只读 patcher 在核心函数调用外层注入 `CFU_KERNEL_BEGIN/END`（不修改 submodule，仅作用于 run workspace）。
- **报告中同时展示**：`e2e_speedup`、`kernel_speedup`、`harness_share_pct`（基线外壳占比），让实验数据完全透明。

#### 4. 增加“禁止加速 Harness / Verification 代码”的规则与审计
- **Prompt 约束**（[prompts.py](file:///home/jzj/work/CfuGym/agents/cfu_design_agent/prompts.py)）：明确要求自定义指令只能服务于算法核心 kernel，禁止为 `*_digest`、`fnv1a`、checksum、`init_heap`、数据构造或验证辅助代码设计专用硬件指令。
- **Integrity 约束**（[embench_integrity.py](file:///home/jzj/work/CfuGym/agents/cfu_design_agent/benchmark/embench_integrity.py)）：在 `custom` benchmark 净化后，`benchmark_body` 内已无 `*_digest`；进一步可对 `custom` 增加结构检查，禁止删改非核心的校验调用结构。
- **Review 审计提示**：在 `review` 报告中自动标注 ISA 指令名称/说明中若出现 `digest` / `hash` / `fnv` / `checksum` / `verify`（且 benchmark 本身非密码哈希类如 `md5sum`/`nettle-sha256`/`crc32`），发出 `harness_over_specialization` 告警。

#### 5. 为“朴素算法 Baseline”补充强标量对照（Strong-Scalar Reference）
对于算法本身有明显纯软件优化空间的 benchmark，**不破坏与外部论文（如 APS）的可比性，而是提供双基线**：
- **`ntt`**：保留 APS 原版 `pure_ntt`（`% 3329`）作为 `naive_scalar_cycles`（用于对齐 APS 论文），同时记录一份纯软件 Barrett/Montgomery 约简的 `optimized_scalar_cycles`。
- **`median3x3`**：记录插入排序版 + 9-element sorting network 标量版。
- **`popcount-hamming`**：记录 `pop8[]` 查表版 + SWAR bit-parallel popcount 标量版。
- 论文/报告同时给出 **vs. Naive-C** 与 **vs. Optimized-C** 两个加速比，清晰拆分“算法改进红利”与“微架构/硬件并行红利”。

---

### P2：面积约束与公平 PPA 评价体系

#### 6. 分级面积预算（Area Tier）与效率指标
在 `cli.py` / `cost_budget.py` / `flow/optimize.py` 中引入可配置的资源分级，避免不同架构量级混在一起只比加速比：

| Tier | 定位 | 建议 Vivado CFU LUT 预算 | 建议 Yosys Generic Cell 预算 | 适用研究对比对象 |
|---|---|---|---|---|
| `isax` | 轻量级指令扩展（无大 scratchpad） | ≤ 2,000 LUT | ≤ 15,000 cells | APS / 轻量 RISC-V ISAX |
| `cfu`（默认推荐） | 标准 CFU（允许小型向量 RF / 局部缓冲） | ≤ 5,000 LUT | ≤ 35,000 cells | 标准 CFU-Playground / 嵌入式加速器 |
| `coprocessor` | 粗粒度 DMA 协处理器（允许大 scratchpad） | ≤ 15,000 LUT | ≤ 100,000 cells | 专用协处理器 / HLS DMA 加速器 |

同时在 `report.md` 与 Pareto 选优中增加：
- **CFU/SoC 面积占比**（如 `CFU LUT / SoC LUT`）
- **面积效率指标**：`Speedup / kLUT`（每千 LUT 带来的加速比）与 `EDP`（Energy-Delay Product，基于 Vivado 功耗与仿真周期）
- **Prompt 工程指引**：在 Verilog/Spinal 提示词中明确提醒——大容量片上缓存（≥ 256 B）应采用同步读单/伪双口写法的 BRAM/LUTRAM 友好结构，避免声明 2R2W 异步读大寄存器阵列（如本次 `sp[0:127]` 吃掉 11k LUT）。

---

## 4. 测量协议版本与实施顺序

由于 P0 会直接改变 baseline cycles（去掉 `-fno-inline` 和 `*_digest()` 后，标量 baseline 会变快、测量更真实），**必须升级测量协议版本号**以防新旧实验数据混比：

- 将 `embench.py` 中的 `MEASUREMENT_PROTOCOL` 从 `cold_single_invocation_v1` 升级为 **`cold_single_invocation_v2`**，并纳入 profile cache key（自动失效旧缓存，防止复用旧 baseline cycles）。
- **建议实施顺序**：
  1. **Step 1（P0）**：修改 6 个 `benchmarks/custom/src/*/*.c` 移出计时区 `*_digest()` 及 `ntt` 的 `memcpy`；在 `embench.py` 构建选项中移除 `-fno-inline`；升级协议到 `v2` 并全量重测 6 个 custom + 19 个 embench-iot 的新 baseline cycles。
  2. **Step 2（P1）**：在 `boardsupport.c` / `embench.py` 增加 `CFU_KERNEL_BEGIN/END` 双层计时；补充 `prompts.py` 禁止加速 harness 的规则与 review 告警。
  3. **Step 3（P2）**：在 `cost_budget.py` / `cli.py` / `optimize.py` 接入 `--area-tier` 与 `Speedup / kLUT` 报告字段，并补齐 `ntt`/`median3x3`/`popcount-hamming` 的强标量对照基线。
