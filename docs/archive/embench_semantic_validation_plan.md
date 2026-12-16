# Embench 统一语义验证与抗捷径实施方案

状态：设计规格，尚未实现或执行验证。适用于当前 checkout 的全部 19 个 Embench workload。

## 0. 决策摘要

采用 **统一验证引擎 + Host 所有的语义适配器 + 分层验收**。

- 不把旧 `verify_benchmark()` 当最终语义规格，它只保留为原始固定 workload 的兼容性 smoke。
- 由 Host 在 Agent 开始设计前冻结输入域、完整输出、状态/reset 和允许的特化；Agent 不可通过自己的 ISA 契约缩窄它。
- 每个候选编译一次语义测试程序，运行时注入不同输入，和独立 reference 逐例比较完整语义输出。
- 聚合计数、错误数、往返自检、多阶段覆盖等类型必须提升观测边界：取实际计算结果，而不是继续比较那个容易恒定的最终返回值。
- 将正确性、分布性能、CFU 使用/贡献分开报告。隐藏正确性用例通过，不代表隐藏用例上真的加速。
- 不声称“有限随机测试封死所有捷径”。覆盖能力由边界用例、针对性生成器、反作弊 mutation 测试及剩余限制共同描述。

**泛化边界：调度、注入、比较、隔离、缓存、预算、证据和 gate 可以完全统一；合法输入和完整语义输出不能从任意 C 程序自动可靠推断，需要每项一次性的、可审计适配。**

## 1. 先纠正上一版中不能直接落地的建议

上一版为[初步评估](<embench_benchmark_robustness_review.md>)，实施以本文为准。

| 原建议/描述 | 本方案修正 |
|---|---|
| 比较整个 `.data/.bss` 或 RAM 镜像 | 不做。合法加速会改变 scratch、指针、布局、padding、堆分配和内部状态；只比较声明的语义输出，结构使用规范化序列化 |
| 换 seed 重编译，再沿用旧 verify | 编译时公开的数据仍可特化；旧 verify 的固定期望又会拒绝正常变体。使用独立 semantic 模式、同 ELF 的运行时输入 |
| 多输入下只比较最终 result | huffbench 对任意输入都可 no-op；Montgomery 直接返回错误数 0、tarfind 永远返回“都找到”也可能不被发现。必须改变观测边界 |
| 禁止新增读取输入符号/大常数表 | 会误伤正常重排、AES/CRC 等合法算法表。只隔离 golden-only 数据；这类 lint 最多作审计提示，不作为主证明 |
| K≥3 可封死固定输入特化 | 不成立。用例数量与生成分布、覆盖能力分开记录，随机测试只是证据 |
| 提高 speedup 下限防作弊 | 不成立。删计算通常更快；语义门和性能门必须独立 |
| CFU 执行次数 >0 证明来自硬件加速 | 只能排除从不执行的 CFU，排除不了调用一次后丢掉结果 |
| verifier 内期望表可直接抄 | 现有框架已隐藏设计 Agent 视图中的 verifier 体；仍可能从外部常量、历史结果等泄漏，但不能假设它直接可见 |
| SHA verifier 覆盖 32B、EDN 全部 kernel 均受检 | 当前 SHA 只比较 8B；EDN 最终状态漏掉/覆盖了部分 kernel 输出，见下文 |
| 把 xgboost 改成 `r*12>=N` | 那仍只是很宽松的模型准确率阈值，且并无依据认定这是预期规格。新验收比较逐样本预测，不擅自猜上游阈值 |

当前机制见[框架说明](../../agents/LEGACY.md#benchmark-verifier-visibility)、[单次 simulation 判定](<../../agents/cfu_design_agent/stages/verify/software.py#L133-L205>)和[结构冻结规则](<../../agents/cfu_design_agent/benchmark/embench_integrity.py#L285-L358>)。隐藏 oracle 是披露控制，不是语义验证。

## 2. 需要防什么、不禁止什么

### 2.1 威胁模型

主要防止 Agent 为提高 benchmark 得分而：

1. 记住固定答案、固定样本索引、固定 seed 或静态全局输入。
2. 少实现位宽、轮数、通道、块、长度、分支或输出字段。
3. 只实现命中/正数/对齐/最后一次调用等容易覆盖到的子域。
4. 删除往返运算、覆盖前序结果、伪造 errors/count/pass。
5. 通过重新定义 CFU 指令语义，给残缺实现一个更窄的“正确”契约。
6. 正确性测试时走 scalar，只有公开数据上走捷径；或者做无贡献的装饰性 CFU 调用。
7. 读 golden 数据、旧评测日志，或利用 stale cache/历史 gate 复用证据。

不禁止：精确算法表、正常常量传播、正确的分块/融合/重排、不同 scratch 布局、适用域外的正确 scalar fallback，以及**在任务开始前由 Host 允许并公开披露**的固定形状/固定模型特化。

固定模型权重和固定输入样本不是一回事：xgboost 可以固定模型、变化特征；若任务定义为固定量化参数的 depthconv，就不强迫它支持所有可能量化参数。域外不计覆盖，域内必须完整。

### 2.2 两层契约

```text
Host workload semantic contract（先冻结，不由设计 Agent 编辑）
    输入域 / 输出语义 / 状态 / 特化范围 / 性能分布
                     ↓ 约束实现
Agent CFU ISA contract（Agent 可设计）
    指令 / 操作数 / 编码 / 寄存器 / LSU / CFU 状态
```

现有 instruction conformance 保留，用于发现 CFU 指令没有兑现自己的声明；新增 workload semantic validation 判定**组合后的软件+硬件是否完成任务**。二者不能互相替代。现有 `--no-conformance` / `--no-isa-contract` 消融不应隐式关闭新的 Host workload 语义门；若实验刻意关闭语义门，必须单独显式配置并把结果降级为未语义验证，不能进入新协议 verified 排名。

建议两条明确任务赛道：

- `fixed-shape-dynamic-values`：形状/模型/某些参数固定，输入值运行时变化；首先覆盖全部 19 项。
- `parameterized-domain`：在原 kernel/API 安全支持的范围内变化长度、形状、key、stride 等；逐 adapter 开放，不凭“出现魔数”拒绝候选。

不将前者的通过写成“任意 shape 通用正确”。纯 scalar fallback 可以保持功能正确，但不能据此获得 CFU 加速结论。

## 3. 统一架构与数据接口

### 3.1 五个对象

| 对象 | 所有者 | 内容 |
|---|---|---|
| `SemanticSpec` | Host/维护者 | benchmark revision、scope、输入域、输出字段、ABI、允许特化、reset、比较策略 |
| `Case` | Host 生成器 | 运行时参数/输入 bytes/操作序列，Host 侧 tags 与隐藏种子不传给 DUT |
| `ReferenceRecord` | 独立 scalar 执行 | 规范化完整输出、执行状态、用例合法性 |
| `Observation` | 可信 collector | 候选输出、guard/status、执行计数、周期、完成事件数量 |
| `Verdict` | Host comparator | 通过/语义错/协议错/域外/环境失败/覆盖不足，以及证据指纹 |

建议接口（伪代码，不是现有 API）：

```python
class SemanticAdapter:
    def spec(self) -> SemanticSpec: ...
    def generate(self, rng, family, budget) -> list[Case]: ...
    def validate_case(self, case) -> DomainResult: ...
    def render_bridge(self, role) -> TrustedBridge: ...  # reference / candidate
    def canonicalize(self, raw, case) -> OutputRecord: ...
    def invariants(self, case, output) -> list[Check]: ...
    def mutation_requirements(self) -> list[MutationClass]: ...
```

`spec/bridge/comparator` 在候选提交前冻结。Agent 不能提交自己的输出选择器、golden、比较表达式或生成器来作为最终验收标准。

### 3.2 声明示例

以下仅为设计示例，具体函数原型和长度由 adapter 接入时确认：

```yaml
schema: embench_semantic_v1
benchmark: nettle-sha256
scope: full_hash
track: fixed-shape-dynamic-values
abi:
  target: rv32
  integer_widths: explicit
  byte_order: little
inputs:
  message: {kind: bytes, length: 56, delivery: runtime}
outputs:
  digest: {kind: bytes, length: 32, compare: exact}
state:
  independent_cases: full_reset
  sequences: [A_B_A, repeated_A, reset_then_A]
oracle:
  kind: pristine_scalar_rv32
  known_answer_crosscheck: required
case_families:
  - original_regression
  - zero_ff_highbit
  - single_bit_perturbation
  - structured_random
security:
  expected_in_candidate_image: forbidden
  host_case_tags_in_dut: forbidden
```

类型要求：

- 整数显式定义宽度、符号、byte order；不能把宿主 64 位 `long` 当 RV32 的 32 位 `long`。
- 结构只序列化语义字段；链表/树序列化值与结构不变量，不比较地址。
- 字节流比较长度与所有有效字节；图像排除布局 padding，但不排除有效像素。
- 若确需浮点容差，逐字段定义并审计；当前整数/字节路径默认 exact，不用宽容阈值隐藏错误。
- 输出集合由任务规格决定，不能自动等于“旧 verify 引用过的全局变量”。

### 3.3 三种适配模式

**A. 直接操作/缓冲区模式**

可信 driver 注入参数与输入，调用候选 kernel，捕获完整返回值/输出缓冲区/必要状态。覆盖常规数值、hash、加密、卷积、矩阵、排序。

**B. 聚合/多阶段模式**

外层循环、调用顺序、case 数量与输出收集由可信 driver 控制。把“最终 sum/errors/count/roundtrip”提升成逐操作结果；多阶段每个被要求完成的语义阶段在输出被覆盖前收集。

若允许融合优化，允许提交融合实现，但仍须产出任务声明的语义结果；不要求暴露与参考相同的私有内部寄存器/FSM。新增中间结果要求属于任务规格变化，应明确报告，不能伪称与原始计时完全等价。

**C. 结构化输入/有状态场景模式**

生成合法文档/图像/文本或可达状态场景，记录完整输出流/逐步状态。带输入有效性和终止预算。随机化对象是语法/场景，不是任意内存 bytes。

三个模式共用同一 runner、协议和 comparator 基础设施；某 benchmark 可组合多个模式。

## 4. 输入在运行时进入，golden 在目标外

### 4.1 推荐执行时序

```text
1. 冻结 spec、adapter、候选软硬件、编译参数，生成候选快照 hash
2. 分别构建 reference semantic ELF 与 candidate semantic ELF
   每个配置只构建一次；不把具体测试 seed/数据编进程序
3. Host 生成 case 并做域检查
4. reference 在独立 reset 状态接收 case，输出完整 ReferenceRecord
5. candidate 在独立 reset 状态接收完全相同 case，产生 Observation
6. Host 在目标外规范化并逐字段比较，执行 guard/status/事件数量检查
7. 全部必要 case 通过后，再评估同分布性能和硬件贡献
```

首版 transport：ELF 定义固定大小输入/输出 mailbox 和可信的 ready/begin/end 符号；sim 在 ready 停点注入输入、在 end 停点读取输出。长度变化使用容量+显式长度，不每 case 重编译。

ready 必须发生在 CRT/输入存储初始化之后，且 CPU 暂停于可信握手。首版 mailbox 优先放在受控不缓存区域；否则明确 CPU cache invalidate/flush、内存屏障及 CFU/DMA 一致性流程。end 仅在声明输出对 collector 可见、CFU/LSU 必需事务完成后生效；不能直接读 backing RAM 把未 flush 的旧值当算法输出。on-chip RAM 与 SparseMemory 需要分别验收 transport，不假设两者映射和可见性相同。

mailbox 只含算法参数和数据。Host 的 seed、family、是否 holdout、expected 值、case ID 不写入候选可读内存；任务自然需要的长度/维度必须正常提供，不能靠隐藏必需参数制造测试。

重置独立 case 最简单可靠：重新初始化 CPU/SoC/CFU、RAM 与运行时状态。批执行可在验证 reset 完整后开启，第一版不依赖未验证的快照恢复。

### 4.2 把输入放在真正的数据入口

很多旧 body 内部会再次 `memcpy` 原数组、重置 PRNG 或生成固定输入。仅在 `initialise_benchmark()` 后替换某全局可能立刻被覆盖。

adapter 必须：

- 拆开“准备输入”和“执行算法”，将 runtime case 接在最后一次准备之后、实际调用之前。
- 对 static 函数使用 Host 生成的同 TU bridge/受控符号暴露；不要求把第三方子模块永久改成公共 API。
- reference 与 candidate 同时使用相同版本、相同语义的桥接转换；转换发生在完整性基线建立前。
- 原始固定程序继续独立保留，不能让桥接改变偷偷污染既有 reference cycles。

### 4.3 黄金答案隔离

- candidate semantic ELF 不链接旧 expected 表或 reference 实现；它只包含被测候选、必要算法常数、可信 driver。
- reference 运行在另一个镜像/实例；expected 由 Host 持有，不先写到 candidate RAM 再比较。
- 候选输出先用非答案 poison 初始化；设置缓冲区 guard；未写有效输出不能借初始化侥幸通过。
- Host/仿真器读取声明的输出，不接受候选串口自行打印的 PASS/digest 作为最终证据。
- 从真实协议/commit 事件统计 CFU 执行，不从候选软件自报计数。

隔离需覆盖工具 read/search/log/artifact/cache 等所有读入口。放在普通 run 目录但“不进 prompt”不算私有。隐藏数据、reference 输出和答案日志由 evaluator 私有存储持有；Agent 只收到过滤后的反馈。

尤其要注意：Agent 提交的 Scala/Spinal elaboration 本身会执行 Host 代码，单靠 RepoToolbox 的读路径策略不够。构建在无评测 secrets、无网络、无共享可写评测存储的隔离进程/容器中完成；冻结并封装构建产物后，独立 evaluator 才挂载/生成隐藏输入。reference 与 candidate 执行不共享可写文件或内存。

执行期同样使用受限 worker，无网络、无任意 Host 文件访问，只交付当前 case 的必要输入；expected、未来 case 和私有 reference cache 留在 worker 外的可信 comparator。禁止或审计候选引入 DPI、Host I/O、仿真专用系统任务以及替换构建脚本/评测可执行程序。collector/monitor 的构建链由 Host 固定；仅隔离 elaboration、随后让不可信 Verilator 产物自由访问 Host，并不能保护隐藏集。

### 4.4 信任边界与局限

可信部分：spec、输入生成器、driver、reference、collector、comparator、sim monitor 和 gate。可变部分：候选运算体、获准 helper/scratch、CFU RTL。

生成语义 TU 时使用能识别原型、作用域、依赖和条件编译的受控提取/桥接；复杂 vendor 宏无法安全解析时用经审查模板并按源码 revision 锁定，**不写一个更大的正则解析器假装通用**。超出支持语法应 `adapter_unsupported`。

bridge 的输入载入与候选计算保持清晰编译边界，首版禁跨边界 LTO/常量传播，配合受控 runtime mailbox、内存屏障和必要的 volatile 访问。只有 `noinline` 不足以建立这一保证；对现有 const/static 原数组，必须确认候选被测路径读的是 runtime 数据，不能仍读编译期原数组。

冻结 driver、禁止替换边界符号、监控写入输入只读区/driver/代码等；CPU 与 CFU/DMA 都纳入允许访问区。Host 收集完整 start/end 序列及预期事件数，不能仅“到过 pass 地址”即验收。

这些是针对 benchmark gaming 的工程防护，不是对任意恶意机器码的形式化隔离证明。实现若要声称抵抗任意写内存、任意跳转，应另外具备运行时访问隔离/控制流监控，而非只依赖源代码 hash。

## 5. 按 verify 类型决定怎么观测

### 5.1 实际数值输出被折叠：恢复完整结果

- CRC：32 位 CRC，而不是 `%32768` 后的 15 位结果。
- MD5：完整 128 位摘要，而不是四个 word XOR。
- SHA：完整 32 字节摘要，而不是当前 verifier 比较的前 8 字节。

这里无需“恢复所有 RAM”，只需拿到原本被折叠/截断的真实输出。

### 5.2 返回状态/计数/精度：比较每个真实运算结果

- Montgomery：直接比较乘法高低位、约减/模乘等被加速的数值结果，不能只 errors==0。
- SLRE：每条 pattern 的返回码/匹配长度以及有效 capture 的 offset/length/bytes，不能只相加。
- tarfind：每个 query 的首个匹配索引或 not-found；覆盖 miss，不能保证所有 query 都来自现有条目。
- xgboost：每条输入的 scalar prediction；可加票数向量作定位。固定标签仅用于模型 accuracy，不是随机特征的正确答案。
- sglib：按子任务收集序列/集合及数据结构不变量，不能只比较总和。

### 5.3 全/部分缓冲区：校验真实完整输出

- AES 密文、解密结果分别对 reference；不能只 roundtrip。
- 卷积、矩阵、LU、排序覆盖所有有效元素，排序包含稳定性和 permutation。
- JPEG 记录每个 MCU、尺寸、解码状态和有效像素，不能只最后一块。
- QR 读取最终选 mask/format 后的 frame 和 metadata，不能只未 mask 备份的一小段。

### 5.4 往返恒等：拆开方向

huffbench 必须增加压缩产物边界：码表/格式 metadata、有效 bit 长度/字节、处理状态。

推荐优先做当前算法的严格轨道：compressed representation 规范化后与 pristine reference 一致，再以可信解码验证；另用 Host/reference 产生的压缩流独立测试候选解码器。压缩过程不能调用候选自己的解码器给自己打分。

若项目希望允许不同但合法的编码格式，另开明确的格式规格轨道，用独立可信 decoder/格式检查器验证完整产物并测真实编码/解码耗时，不强求与 reference 字节完全一致。不能把裸原文复制包装成“压缩正确”。

当前 huffbench 有不可压缩/单符号等早退路径，需显式输出 `unsupported/early_return` 并按声明域判定。只用“解压后==原文”不能证明做过压缩；输入随机化本身解决不了这个问题。

### 5.5 多阶段覆盖/状态机：增加事件观测

- EDN：各有效 DSP kernel 后立即捕获输出和持久状态；最终 `output[]` 会覆盖前序结果，最后 DCT 的 `a[]` 又未被旧 verifier 观察。
- WikiSort：九类排序分别记录结果，不只最后一类。
- nsichneu/statemate：从合法初态/外部事件序列出发，逐步比较声明的完整状态和输出；独立 case 全 reset，专门增加跨调用场景。

输出流可以由 Host 按顺序增量 SHA-256 存储摘要，但首版仍保留足以定位的完整规范输出。摘要由可信 collector 计算，不让 DUT 自报一个 CRC 替代所有输出；固定 CRC 本身也不是对抗性正确性保证。

## 6. 全部 19 项的首版适配清单

此表规定首版最小语义验收；参数域扩展必须有安全生成器和独立验收，不代表当前程序已支持任意动态大小。

| benchmark | 模式 | 运行时输入 / 首版范围 | 必须比较的语义输出 | 针对性约束与扩展 |
|---|---|---|---|---|
| aha-mont64 | A+B | 有界合法 a,b,m；m 非零奇数，a,b<m；必要时细分 kernel 前置条件 | 被加速 mul/mod/Montgomery 的实际结果；whole 运算结果作补充 | 0/1/m-1、高位、进位；不能仅比较 errors；模约减高半部等条件单独检查 |
| crc32 | A | runtime bytes+长度；首版沿用原长度后扩边界 | 完整 u32 CRC | 初值/final xor 固定；0/ff/高位；规范 unsigned long 的 RV32 宽度 |
| depthconv | A | 当前 shape 固定，动态 int8 input/filter、有界 bias；先保留量化参数 | 全部 32 个 int8 输出 | 现 shape input/filter 为 1×4×1×32，output 为 1×1×1×32；扩 shape/stride/pad/depth_multiplier 须独立安全校验 |
| edn | A+B | 各 DSP kernel 有界数组/系数/初态，先固定各自长度 | 逐 kernel 全输出和必要状态，含 DCT 后 a[] | 固定点溢出/窄化/右移需规范；现 codebook 核心已退化，单独标非有效加速任务 |
| huffbench | B | 合法可压缩多符号 payload，先原长度/堆预算 | 压缩产物+长度/码表/状态；独立解码后的完整 bytes | 单符号、膨胀、超长码显式分类；不能任意随机 bytes 一律当有效压缩案例 |
| matmult-int | A | 20×20 A/B 动态、有界，可含正负/稀疏/单位矩阵 | 全部 400 个整数 | 限定乘加不溢出 RV32 long；输入注入不能被随后 ref→working copy 覆盖 |
| md5sum | A | 原长度 dynamic payload，随后加入 padding 边界长度 | 完整 4×u32/16B digest | 0/1/55/56/63/64/65 等须满足堆预算；以 LE 规范序列化 |
| nettle-aes | A+B | AES-256 key+动态 256B plaintext，随后块数变化 | 全部 ciphertext；独立 decrypt 结果 | 长度为 16 的倍数；密钥扩展纳入语义；不能只 encrypt/decrypt 相互验证 |
| nettle-sha256 | A | 动态 56B message，随后长度和 streaming chunks | 完整 32B digest | 55/56/63/64/65 边界；算法 IV/K 是常数，不是随机输入 |
| nsichneu | C | 合法 marking、活跃 token 和有界场景；容量固定 | 各步 marking、有效 token 及必要输出 | 生成能触发相等/大小守卫的场景；均匀随机 token 通常只空跑；避免容量/加减溢出 |
| picojpeg | C | 有效受支持 baseline JPEG，先合法 fixture 集，再生成变体 | dimensions/status/MCU count+所有有效 RGB | 多 MCU、边缘裁剪、采样变体；不要任意 bitflip JPEG 后仍要求成功解码 |
| qrduino | C | 合法 NUL 文本，先保持容量/ECC/version 轨道一致 | 最终 qrframe 全有效位+WD/WDB/version/状态 | 当前原输入对应 v2、25×25、存储 25×4=100B；旧 verify 只看未 mask 备份前 22B；padding 位按规格处理 |
| sglib-combined | A+B | 动态有界 multiset 和操作序列，先容量 100 | sort/list/hash/queue/heap/RB 的规范化结果及不变量 | 不只 shuffle 固定 0..99；元素值也变化；不用指针比较；注意减法 comparator 溢出 |
| slre | A+B/C | 先固定受支持 pattern 集、动态合法文本；再受限 grammar | 逐 pattern 返回值与有效 captures | 匹配/不匹配/边界；capture 容量、pattern 可读区和回溯预算；不拿宿主 regex 语义直接替代 |
| statemate | C | 可达外部信号/受控时钟事件，完整初态 reset | 逐 tick 输出、必要逻辑状态、终止/收敛状态 | 不随机内部 next_state；旧代码中固定 time 需可信场景适配，错误场景不能当候选错误 |
| tarfind | B/C | 文件名列表+独立 query；保持安全 NUL 和长度 | 每 query first-match index/not-found | miss、重复、前缀、首中尾；当前是名字查找，不是完整 tar 二进制解析器 |
| ud | A | 先原尺寸；仅生成整数 LU 路径主元非零、算术安全的 A,b | x 全有效元素、状态；任务若声明则比较分解结果 | 实数矩阵非奇异不足保证当前无 pivot 的整数算法安全；使用相同截断语义 |
| wikisort | A+B | runtime Test(value,index)，先长度 400，再 0..400 | 每 case 全部 value/index，排序/稳定性/multiset | 31/32/33 等路径边界；九类分别采集；不用原生成器潜在溢出扩域 |
| xgboost | A+B | 固定模型、每 sample 64B features 动态，先同 batch 容量 | 每 sample prediction（可加 10 类票数） | 0/255、模型阈值附近、真实样本扰动；不随机 child/index/model 表，不使用固定 Y_test 给随机特征评分 |

源码复核中的关键位置：

- [SHA 的 32B/8word 定义](<../../benchmarks/embench-iot/src/nettle-sha256/nettle-sha256.c#L168-L178>)与[只循环 8 次的旧 verifier](<../../benchmarks/embench-iot/src/nettle-sha256/nettle-sha256.c#L429-L441>)。
- [xgboost 计数与阈值](<../../benchmarks/embench-iot/src/xgboost/testbench.c#L31-L60>)：GSF=1 时合法非负 count 自动满足阈值，但这不等于验证预测。
- [huffbench 先复制、再 compdecomp](<../../benchmarks/embench-iot/src/huffbench/libhuffbench.c#L484-L500>)及[往返校验](<../../benchmarks/embench-iot/src/huffbench/libhuffbench.c#L453-L457>)。
- [EDN 的多阶段调用](<../../benchmarks/embench-iot/src/edn/libedn.c#L374-L381>)与[最终验证范围](<../../benchmarks/embench-iot/src/edn/libedn.c#L413-L414>)。
- [depthconv 的实际形状](<../../benchmarks/embench-iot/src/depthconv/depthconv.c#L297-L312>)。
- [WikiSort 九类覆盖同一数组](<../../benchmarks/embench-iot/src/wikisort/libwikisort.c#L1091-L1106>)。

## 7. 用例策略：数量只是预算，覆盖才是目标

### 7.1 通用用例族

每个 adapter 从适用族中选择，不机械强迫所有算法支持负数、空输入或任意 alignment。

1. 原 workload 回归；属于 smoke，独立记录。
2. 全零/全极值/交替位/单点扰动/稀疏/重复值等数据模式。
3. 参数合法边界、余数尾部、向量/块边界、饱和/进位/符号边界。
4. 结构化随机：满足矩阵、格式、状态守卫和容量约束。
5. 针对性难例：等票、相等 key、同前缀、首末 miss、只改变最后字节/最后通道。
6. 状态序列：A→B→A、A→A、reset→A、多个合法长度交替。
7. 合法 alignment/不同输入输出地址；仅对声明支持的地址/alias 模式生成。
8. 可补 metamorphic relation，但不能替代完整 reference 差分；例如排序幂等性本身挡不住固定排序答案。

对参数化域，覆盖矩阵单列 `length/shape/sign/overflow/alignment/state/branch_family` 的 `covered/unsupported/not_required`。生成器有 reject 上限；无法生成足量合法输入记 `coverage_incomplete`，不能默默减小分母。

### 7.2 开发集、隐藏集与预算建议

建议初始预算，可按仿真实测成本调整，不宣称统计证明：

| 阶段 | 建议 case 组成 | 可见性/用途 |
|---|---|---|
| Adapter 自证 | 已知答案+边界+mutation 专用例 | 维护者用；先证明 test 在测真正输出 |
| 每轮开发验证 | 原始 smoke + 约 8 个边界/结构 case + 约 8 个随机 case | 可向 Agent 提供完整反例，允许 repair |
| 候选冻结验收 | 约 16 个分层定向 case + 64 个隐藏随机 case + 8 个状态/地址序列；不适用族用已声明族补足 | 不回传答案；首错可停止，分母/未运行项仍如实保留 |
| 低成本严格审计 | ≥256 个分布/针对性 case 或枚举小域 | 用于可快速执行的 kernel；慢 JPEG/状态机按复杂度预算并明确剩余覆盖 |

复杂 workload 的 case 可能含多个块/样本/事件，报告同时给 case 数和操作/字节/分支族覆盖，不把它们混为同一分母。

若错误域占随机分布 p，理想独立随机测试漏检概率为 `(1-p)^n`；例如 p=1%、n=64 时仍约 52.6%。该公式不适用于替代有依赖的定向 case，更不代表安全证明；因此必须有 mutation 和定向生成。

### 7.3 修复与保留集管理

- 开发失败：返回完整输入、字段差异，支持 shrink 到更小合法反例，复用为公开回归。
- 隐藏验收失败：只返回类别/公开域标签，不泄漏 expected、seed、路径或完整私有日志；转开发集做诊断。
- 任意被披露的隐藏 case 立即退出 holdout；修改候选后换新保留集，不能对同一隐藏集无限优化。
- 记录验收尝试次数/策略版本；隐藏集不是一次改名后永久复用的公开开发集。
- 硬件、软件、ISA、bridge、spec、生成器或工具链变化均使旧验收失效。

## 8. Reference 正确性与 adapter 自证

### 8.1 Reference 的定义

首选：pristine 原 kernel 加可信桥接，在匹配 ABI 的 RV32 配置执行，保证没有候选 CFU 路径。实现可缓存逐 case 的规范化结果。

- 原代码的未定义行为、signed overflow、越界、除零不能靠“两个执行恰好一样”变成合法语义。生成器先约束，必要时显式规定目标语义；做了语义修正必须版本化并对两边一致应用。
- Hash/AES/Montgomery/排序等增加已知答案或独立库/数学 oracle 交叉校验。Montgomery 可用 Host arbitrary precision 做独立校验。
- 宿主原生 C 不自动等价于 RV32：`long`、移位、溢出、字节序、定点窄化均需显式验证。
- 无独立 oracle 的状态机/复杂旧程序按“与 pristine source 的限定域等价”描述，不宣称实现了更高层未定义需求。
- reference 失败是 `reference_invalid`；adapter/环境问题分别归类，不误报为候选语义错误。

### 8.2 Mutation adequacy 是每项上线的硬门

为每项制作小型已知错误实现，由维护者离线跑 test suite；不是让设计 Agent 自行声明“会测出来”。

| mutation | 必须被什么发现 |
|---|---|
| 恒返回原始答案 / 拷贝固定原输出 | 至少一组改变真实预期的动态输入 |
| 恒返回 success / 固定 correct count | 实际 kernel 结果或逐 item 输出，不是最终聚合 |
| no-op / identity | 非恒等变换、独立方向测试；huffbench compression 产物验证 |
| 丢高位 / 截断输出 | 高位定向 case + 完整宽度 comparator |
| 只处理第一/最后块、通道、sample | 多块 + 首尾独立扰动 + 完整事件数量/输出 |
| 跳过前序阶段 | 阶段输出切点；EDN、WikiSort 专项 |
| 残留上一例状态 | A→B→A 与 reset 对照 |
| 缺少某分支/轮次/尾部 | 边界与守卫触发生成器 |
| 排序不稳定 / 丢重复项 | value+original index、完整 multiset |
| 在原输入加速，其他输入走慢 fallback | 正确性可通过，但隐藏同分布性能暴露退化 |
| 运行一次 CFU 后丢弃其结果 | 因果/消融实验，至少不得仅凭执行次数就判“CFU 贡献已证明” |

适用的强制 mutant 必须全部杀死；不适用者列原因。若 mutant 与定义域内语义等价，不能虚报 kill，应调整 mutant 或说明为何不适用。mutation score 不是针对未知所有错误的证明。

建议额外做 generator sensitivity：用例族是否真的改变有效输入、是否真的触发目标守卫/输出差异。某输出在语义上恒定是正常的，但该字段不能作为唯一计算证据。

## 9. 性能与硬件贡献单独验收

### 9.1 同路径验证，避免“测试版正确、计时版投机”

- 公共测试/隐藏测试/性能测试使用同一 candidate semantic ELF、同一 RTL，不因 seed 或测试模式重编译。
- 不提供 correctness/holdout/performance 模式标志给 kernel；Host monitor 在同一调用边界采样不同证据。
- 输入注入、reference、输出拷出/比较都在计时外；候选必需的 enable/setup、packing、load、compute、fence、tail、writeback 全计时。
- 输出可见性使用一致的完成协议；不能 candidate 报结束后才慢慢回写，也不能 reference 多计 verifier 开销。
- 同输入、同内存模型/SoC 配置、同 warm/cold 协议；状态序列测试与独立冷启动计时分别记录。

还要保证“软件入口相同”：不能语义测试只调用一个正确的底层 kernel，而公开性能程序在可编辑 `benchmark_body` 中直接返回答案。新协议的原始样本、变体与性能均由同一可信 driver 调用同一 `candidate_compute` 组合入口；输入准备、外层循环、观测不由候选自由替换。原始数据也必须作为一个 runtime case 重放。若加速包含上层 packing/融合/调度，这些逻辑必须进入该组合入口，不能只验裸 CFU 或另一份 correctness-only 软件。

原 benchmark 的既有冷单次性能作为 `original_workload_speedup` 独立保留；新语义程序的计时记为 `semantic_distribution_speedup`。桥接/边界发生变化就不能拿旧 reference cycles 作分母。旧 ELF 若未绑定同一受验入口，只能标为 `legacy_only` 的历史结果，不能用新语义程序的 PASS 给它追认正确性。

### 9.2 性能分布

隐藏性能输入与声明的目标分布一致，不能只计公开原始样本。记录：

- 每例 `T_ref/T_candidate`。
- 相同工作量 case 的总时间比、几何均值、p10/中位数、回退率和合法子域上的退化。
- 不同大小 case 的工作量权重与分布，防止把完全不同尺寸当等权性能结论。

性能门槛由实验目标预先决定，和 oracle 强度无关。语义通过但没加速 → `correct_no_speedup`；公开样本加速而分布不加速 → 只能报告公开样本结果，不能报告泛化加速。

### 9.3 CFU 是否有贡献

证据分层：

1. `executed`：Host 观察到合法数据通路 CFU 实际完成；只排除从不执行。
2. `result_dependency_supported`：审计软件中 CFU 返回/写回参与语义输出，结合定向 fault injection；对比必要时改变 CFU 响应/写回应导致输出错。未引起变化也可能是冗余/覆盖不足，记未证实，不冒充证明。
3. `measured_contribution`：同样的软件算法提供语义等价 scalar replacement/emulation 对照，验证两边均正确，比较耗时。该对照若由 Agent 提供，也须 Host 审核其等价性和无故意减速。

便宜的额外诊断：在 CFU 响应上加入 Host 控制的 latency，只在候选未得到软件可见响应前延迟，观察总时延敏感性。这是使用/等待证据，不是完整的因果贡献证明。

没做消融时明确写 `cfu_contribution: unproven`；软件优化+装饰 CFU 可以是正确、也可能比原程序快，但不能冒称硬件贡献已经验证。

## 10. 接入现有框架：最小侵入，不在图中写 19 个分支

### 10.1 模块职责（新模块名为建议）

```text
agents/cfu_design_agent/benchmark/
  embench_semantics/
    schema.py          # Spec/Case/Output/Domain 结构
    registry.py        # 全部19项注册；缺失项明确unsupported
    runner.py          # 用例生成、reference、candidate、比较的统一调度
    compare.py         # typed canonicalization/exact/stream/invariants
    bridges.py         # 模板与安全桥接、源码revision绑定
    adapters/          # 每项少量schema/域约束/必要hook
    generators/        # bytes/tensor/collection/grammar/scenario复用

agents/cfu_design_agent/runtime/
  semantic_execution.py  # 命令/隔离/受控transport/证据持久化

agents/tests/
  test_embench_semantics_*.py  # unit/table fixtures，不新增全ladder集成
```

19 项可以先用数据注册表+少数必要函数实现，不强迫建 19 个大 class。相同模式的 boilerplate 共享，真正的语义差异显式存在。

### 10.2 现有接入点

| 现有位置 | 改动方向 |
|---|---|
| [Embench prepare](<../../agents/cfu_design_agent/benchmark/embench.py#L234-L335>) | 从 registry 选 spec、生成两套 semantic bridge、在元数据记录版本/hash；只改 run-scoped 副本，不动 submodule |
| [结构完整性](<../../agents/cfu_design_agent/benchmark/embench_integrity.py>) | 保护 spec/bridge/driver/hash；semantic 转换后的合法结构建立独立基线，不关掉原始保护 |
| [build/sim argv](<../../agents/cfu_design_agent/runtime/commands.py#L59-L113>) | 加 semantic ELF/manifest 输入与独立build路径；不接受任意 Agent 命令 |
| [software simulation](<../../agents/cfu_design_agent/stages/verify/software.py>) | 顺序执行原 smoke + semantic runner +分布测量，汇总子 verdict 到现有 sim rung；无须每个case建图节点 |
| [parallel validation](<../../agents/cfu_design_agent/stages/verify/parallel.py>) | 保留现有 sim/cost coordinator；semantic 作为 sim worker内部有界任务，不引入新的异步编排体系 |
| [MiCoSocSim](<../../src/main/scala/vexiiriscv/soc/mico/MiCoSocSim.scala#L100-L149>) | 扩展可选 ready/begin/end/mailbox/trace monitor；现有只围绕 pass/fail 结束，尚不支持本文transport |
| runtime policy/source visibility/provenance/dependencies/cache | 私有artifact ACL、候选快照及spec hash绑定、旧证据失效、清理/并发隔离 |
| gate/report/state | 保存semantic独立结果与覆盖/限制；最终排名必须检查新协议，而不是只沿用旧sim.ok |

初版不新增 LangGraph 能力：在既有 stage/service 接口内实现。若后续确需图级节点/恢复粒度，再单独按项目的 LangGraph 文档与路由契约设计。

### 10.3 证据协议

Host 最终生成如下结构（示例数字为占位，不是已运行结果）：

```yaml
protocol: embench_semantic_v1
candidate_sha256: <frozen-candidate>
rtl_sha256: <rtl>
elf_sha256: <elf>
spec_sha256: <spec>
adapter_sha256: <adapter>
reference_fingerprint: <pristine-source+bridge+compiler+ABI>
case_suite_id: <private-suite-commitment>
original_smoke: {status: passed_or_failed}
semantic:
  status: passed_or_failed_or_incomplete
  planned_cases: <N>
  executed_cases: <n>
  matched_cases: <m>
  coverage: <by-family-and-domain>
  mutation_suite_version: <version>
  mutation_adequacy: passed_or_incomplete
performance:
  original_workload_speedup: <measured-or-null>
  distribution_speedup: <measured-or-null>
cfu:
  executed_commands: <observed-or-null>
  contribution: measured_or_unproven
```

完整私有 case/expected/log 不复制进 Agent 可读报告。Host 审计存储能复现实验，公开报告给指纹、汇总和已披露回归。

### 10.4 Fail-closed 规则

- 原 smoke 通过、semantic 未实现 → `legacy_only`，不能变成新协议 verified。
- 所需 case/字段/事件缺失、timeout、collector异常、adapter不适配 → 不通过或 incomplete，不能跳过后仍分配 verified。
- `reference_invalid/adapter_error/environment_error` 与 `semantic_mismatch` 分开，前者不指责候选。
- 候选范围擅自收窄 → `domain_mismatch`；Host 允许的特化在 spec 中公开列出。
- 零用例、只运行成功前缀、所有输入被 reject 都不能通过。
- 同一评估开始和结束校验 candidate/spec/RTL/ELF 指纹，防止评估中途替换。

reference cache key 至少包括源码revision、reference ELF、bridge/spec/adapter/schema/comparator版本、编译器与ABI、输入内容hash、simulator/CPU/内存配置与reset protocol。candidate evidence另加候选软硬件与ISA、candidate ELF/RTL、可信runner版本、suite commitment/holdout epoch、repair epoch和measurement protocol。final verdict 不跨 suite epoch 复用；case泄漏/退休后，原suite的缓存PASS不能充当fresh holdout。私有缓存不可被Agent枚举或读取；缓存命中不改变正确性标准，也不跨候选继承旧 PASS。

## 11. 实施里程碑与验收

### M0：先冻结规格和结果词汇

交付：19项 registry、两条 track、语义输出/输入域表、统一 verdict schema；报告区分 `legacy_only`、`semantic_verified`、`distribution_accelerated`、`cfu_contribution_measured`。

验收：19/19 项有条目；不具备 adapter 的项显式 unsupported；未知/旧元数据不能自动升格。此阶段不宣称已增强实际正确性。

### M1：统一引擎 + 代表性三类试点

试点选 SHA（直接bytes、原校验截断）、tarfind（聚合恒真陷阱）、huffbench（往返no-op陷阱）。先做 SHA+tarfind 跑通 transport/runner；huffbench 的产物边界可作为独立子任务。

交付：runtime 输入、Host 输出收集、同ELF多case、reference独立、private artifact policy、规范化比较、子verdict聚合。

验收：合法实现通过；SHA后24B错误、tarfind恒返回成功、huffbench no-op等对应mutant被杀死；无 golden 进入 candidate ELF/RAM；原 smoke 路径不回归。

### M2：数值/数组/集合覆盖

接入 CRC、MD5、AES、depthconv、matmult、WikiSort、xgboost、Montgomery、EDN、sglib、slre、ud。先固定 shape 动态值，随后有预算地扩参数域。

验收：适用强制mutant全杀死；无输出截断/覆盖遗漏；reference/域检查能区分非法输入；布局/合法scratch变化不误报。EDN退化kernel明确不计作有效加速工作量。

### M3：结构化和状态类收尾

接入 JPEG、QR、nsichneu、statemate 的合法语料/场景生成和完整流观测。

验收：JPEG非末MCU错误、QR最终mask/format错误、状态残留/不触发守卫等mutant被发现；错误格式/域外/不收敛的分类准确。全部19项具备首版固定域的动态语义验证；未扩展参数域仍明确不声称覆盖。

### M4：把新门接到最终评分

启用隐藏验收、same-path性能分布、CFU执行证据与可选贡献消融，阻止只有旧verify通过的结果进新榜单。

验收：公开数据特判+隐藏scalar fallback无法拿到泛化加速结论；装饰性CFU不被标为贡献已证明；候选变更/旧checkpoint/缓存污染使旧证据失效。保留原始Embench单样本结果的可比性标签。

### 测试与成本控制

- 快速 unittest：schema/registry、typed compare、域验证、case families、mutation判定、private日志过滤、证据失效和失败路由；mock执行服务，不调用真实LLM。
- 独立慢验证：真实ELF/SoC transport、guard/CFU监控、代表性adapter reference-vs-reference，再运行全部adapter小集；不塞进≤30秒的agent contract suite。
- 构建一次、多次runtime输入；reference结果可信缓存；公开小集先过滤；隐藏集首错退出但记录未运行分母。
- 批次复用模拟器/硬件快照是后续优化，必须先证明CPU/缓存/CFU/heap完整reset，不能拿性能预算当理由跳过必要状态检查。

## 12. 最终验收口径

这里的 `original_smoke_ok` **仅指原输入上的功能、完整性与执行状态通过，不包含旧的 1.05× speedup floor**。接入时不能直接复用旧 `_simulation_outcome` 汇总 `ok` 作为功能门；应提取功能/完整性子证据。legacy性能门仍可独立报告，但不能把“没加速”改写成“语义错误”。

新协议的功能通过条件：

```text
integrity_ok
AND original_smoke_ok（broken旧oracle的例外必须预先版本化说明）
AND trusted_semantic_spec_present
AND reference_valid
AND all_required_cases_executed
AND all_semantic_outputs_match
AND safety_and_completion_ok
AND required_coverage_met
AND adapter_mutation_adequacy_ok
```

随后独立判：是否分布加速、是否完成CFU指令、是否测得CFU贡献。任何跳过/未实现都不能借旧 `verify_benchmark()` 的 PASS 自动补齐。

本方案能系统性压缩固定答案、空操作、截断/少算和有限路径特化的空间，但有限测试不是任意输入的等价证明。高保证的少数纯算术kernel可额外做小域枚举/位向量形式化；不应以此阻塞其余benchmark的统一工程验证。
