# Embench verify/benchmark 抗捷径(anti-shortcut)评估与加强方案

> **历史初稿，实施以[统一语义验证详细方案](<embench_semantic_validation_plan.md>)为准。**
> 本文下方保留初稿分析，但以下描述已被复核更正，不能直接据此实施：
> 1. 不比较整个 RAM/`.data/.bss`；只比较显式语义输出。换输入不能继续依赖旧固定期望 verify。
> 2. 不用按 seed 重编译、K≥3、提高 speedup 下限来声称封死捷径；改用同 ELF 的 runtime 输入、定向覆盖和 mutation adequacy。
> 3. 不能禁止新增输入读取或所有大常数表；输入访问和精确算法表合法，golden-only 数据应移出 DUT。
> 4. 框架已隐藏设计 Agent 视图中的 verifier 体，不能假设表内答案直接可见；CFU 执行次数也只证明执行，不证明贡献。
> 5. SHA 旧 verify 实际只比较前 8 字节；depthconv 的实际 input/filter shape 为 1×4×1×32、output 为 1×1×1×32，不是初稿所写形状。
> 6. JPEG 只检查最后 MCU；EDN 部分前序输出被覆盖且 DCT 未受检；QR 的 22B 来自未 mask 备份，不是完整最终 frame；WikiSort 只验证最后一类。
> 7. xgboost 不应擅自猜测准确率阈值修法，语义验收应比较逐样本 scalar prediction。


背景:框架内的 CFU 设计 Agent 在做软硬件协同设计时,容易寻找捷径——针对 benchmark
的**固定输入数据**实现功能不完整的加速方案(只对这一份数据正确的 datapath、直接返回
魔数、拷贝期望值表等),却能通过当前全部正确性门禁。本文评估
`benchmarks/embench-iot` 各 benchmark 的"松弛度"(可被捷径绕过的难易),并给出分层
加强方案。所有路径相对于仓库根目录。

## 1. 当前正确性判定链路与残余攻击面

判定链路(见 `agents/cfu_design_agent/benchmark/embench.py`、
`agents/cfu_design_agent/stages/verify/software.py` 的 `_simulation_outcome`):

1. **Embench 自带 oracle**:`verify_benchmark()` 返回非 0 为通过;harness 向
   `embench_main.c` 注入 `EMBENCH_VERIFY` 诊断行(`instrument_embench_main`)。
2. **result 标量一致性**:reference 与 cfu 两个构建打印的 `result`(`benchmark()`
   返回值)必须相等(`parse_verify_result` → `_simulation_outcome` 的 `mismatch`)。
3. **结构完整性**:`benchmark/embench_integrity.py` + `embench.workspace_tampering`
   冻结 oracle/harness 字节、函数签名、entry 函数
   (`benchmark/warm_caches/initialise_benchmark/verify_benchmark`)体与宏;
   **但非 entry 的计算函数体允许任意改写**(by design,软件加速要改 kernel),
   新增 helper、scratch 存储也允许。
4. **指令级 conformance**(`agents/cfu_design_agent/conformance.py`):harness 持有
   测试数据与随机向量、模型提供标量参考,对 CFU 指令做差分微测试,较强;
   但契约域可以收窄(`agents/cfu_design_agent/prompts.py` 明示
   "declared fixed-shape specialization are allowed")。
5. **RTL 固定值 lint**(`agents/cfu_design_agent/runtime/hardware_integrity.py`
   `fixed_compute_result`):只拒绝 RTL 中可静态证明"返回常数"的明显作弊。
6. **CFU 使用检查**(`agents/cfu_design_agent/stages/implement/intrinsics.py`
   `_cfu_call_sites`):只要求 cfu 构建的**源码**里出现一次 `cfu_*()` 数据通路调用
   (静态扫描),**不验证 benchmark 运行时真的执行了 CFU 指令**;死分支/零次循环
   里的装饰性调用即可满足。
7. 性能门限仅 `MIN_EMBENCH_SPEEDUP_X100 = 105`(1.05×,`flow/gates.py`)。

残余攻击面(与观察到的"捷径"一一对应):

- **A. 单一固定输入**:全部 19 个 benchmark 的输入都在编译期固定(静态数组或固定
  种子的确定性 PRNG,如 `wikisort` 的 `srand_beebs(0)`、`matmult-int` 的 `InitSeed`)。
  只对这一份数据正确、对其它输入错误的加速方案能通过 verify、result 一致性和
  conformance(conformance 测的是指令语义,不测 kernel 对算法定义域是否完备)。
- **B. oracle/期望值表可读**:不少 benchmark 的期望值是文件作用域全局,可被 kernel
  直接 `memcpy` 到输出。
- **C. 标量常量 oracle**:`verify_benchmark` 只比较 `benchmark()` 返回的单个魔数。
- **D. oracle 失效**:`xgboost` 的 verify 恒真(见 §2)。
- **E. result 标量弱**:部分 benchmark `benchmark()` 恒返回 0 或返回"命中计数",
  双方对齐一个整数即可。
- **F. CFU 调用装饰性**:静态存在即通过,不要求运行期执行。

## 2. 逐 benchmark 松弛度评估

"可拷贝"指期望值/输入是否为 kernel 可直接引用的文件作用域符号;"抄表"指期望表在
`verify_benchmark` 函数体内(运行时拷不到,但源码文本可被 Agent 抄成新常数表)。

### Tier 0:oracle 失效(最松)

| benchmark | verify | result | 典型捷径 |
|---|---|---|---|
| **xgboost** | `r >= SAMPLES_IN_FILE * (LOCAL_SCALE_FACTOR, GLOBAL_SCALE_FACTOR / 12)`——括号内是**逗号运算符**,取 `GLOBAL_SCALE_FACTOR/12`;harness 固定 GSF=1 → 阈值恒为 0 → `r >= 0` **恒真**。且 `r` 实际是"预测正确数"(注释说是 error 数,是错的) | 预测正确数 ∈ [0,128],单标量 | kernel 直接 `return <参考运行的计数>`(一个常数)即通过全部门禁;或任何碰巧计数相同的残缺 predictor |

### Tier 1:标量常量 oracle(kernel 直接返回魔数即可)

| benchmark | verify | result | 典型捷径 |
|---|---|---|---|
| crc32 | `11433 == r` | crc 值 | `benchmark_body` 直接 `return 11433` |
| slre | `102 == r` | 匹配计数 | `return 102` |
| tarfind | `r == 1` | `found == N_SEARCHES` | `return 1` |
| md5sum | `r == RESULT`(源码里 `#define RESULT 0x33f673b4`,kernel 可直接引用该宏) | 折叠摘要 | `return RESULT` |
| aha-mont64 | `0 == r` | 错误计数 | `return 0` |

共同捷径:`benchmark_body` 返回魔数 + 在零次循环/永假分支里放一个 `cfu_*()` 调用
应付 `_cfu_call_sites` 的静态检查。注意 `benchmark()` 本体不可改,但它是薄封装,
全部计算都在可改的 `benchmark_body` 里。

### Tier 2:全状态 oracle,但期望值可被 kernel 直接读取(memcpy 作弊)

| benchmark | verify 覆盖 | 可拷贝符号 | 典型捷径 |
|---|---|---|---|
| **huffbench** | `memcmp(test_data, orig_data)`(压缩-解压**往返自检**) | `orig_data`/`test_data` 均为文件作用域 | **删掉 `compdecomp` 调用即可通过**(数据没被改,往返自检恒成立);result 恒 0。实际松弛度≈Tier 1 |
| nettle-sha256 | 32 B 摘要 vs `hash` | `hash`(期望摘要)、`msg` 是全局 | `memcpy(buffer, hash, 32)` |
| nettle-aes | `encrypted == expected` && `decrypted == plaintext`(LEN=256) | `expected`、`plaintext` 是全局 | 拷贝两块全局到 `encrypted`/`decrypted` |
| depthconv | `OUTPUT_DATA[32]` vs `EXPECTED_OUTPUT[32]` | `EXPECTED_OUTPUT` 是全局 | 拷贝 32 B;或只实现 depth_multiplier=1、2×2 filter、固定 4×4×2 shape 的特化 datapath |

### Tier 3:期望表在 verify 函数体内(挡运行时拷贝,挡不住抄表/固定输入特化)

| benchmark | verify 覆盖 | 输入 | 备注 |
|---|---|---|---|
| matmult-int | 20×20 全矩阵(400 int) | 固定种子 LCG | 抄 400 个常数或对固定 A/B 特化 |
| edn | 200 long + 状态 | `a[200]`/`b[200]` 全局,固定 | 抄 200 常数 |
| statemate | `Bitlist[64]` + ~20 状态变量 | 固定输入序列 | 只需伪造 ~25 个值 |
| picojpeg | 3×64 输出块(192 B) | 固定 JPEG 流 | 抄 192 B 或只解这一张图 |
| qrduino | 22 B + heap 检查 | 固定输入串 | 抄 22 B |
| sglib-combined | 100 int 数组 + 附加检查 | 固定种子 PRNG | 抄表 |
| ud | `x[20]` + `res == 0` | 固定 | 抄 20 个 long |
| nsichneu | Petri 网终态(少量标量/数组) | 固定初态 | 状态空间小,抄表极便宜 |
| wikisort | 大型 `Test exp[]` 全量对照 | `srand_beebs(0)` 固定 | 抄表成本高,但固定输入特化仍然容易 |

### 所有 benchmark 的共性问题

1. **单输入、编译期固定** → 值域/形状特化(用户观察到的"功能不完整的加速方案")对
   任何 Tier 都有效;conformance 只保证指令兑现其**被声明**的契约,而契约可声明为
   固定 shape/固定 key 的特化(且 prompt 明示允许)。
2. **verify/oracle 强度未进入评分与报告**:scalar-constant 与全状态 oracle 被同等
   对待;xgboost 的失效 oracle 没有任何告警。
3. **result 一致性的信息量极低**(huffbench 恒 0、xgboost 计数、多数为单标量)。

## 3. 加强方案

原则:语义诚实性靠**输入多样性 + 全状态差分**判定,不靠静态 lint 的堆叠;lint 只做
廉价的第一道拦截。`benchmarks/embench-iot` 是只读 submodule,修补一律放在 harness
层(`agents/cfu_design_agent/benchmark/`),需要改上游的另行报告。

### P0:廉价、立即可做

1. **修 xgboost 的 verify,并加 oracle-liveness 自检**
   - harness 侧修补:`prepare_embench_benchmark`(`benchmark/embench.py`)在
     `normalize_local_scale_factor` 旁增加 `normalize_verify_oracles`,把
     `r >= SAMPLES_IN_FILE * (LOCAL_SCALE_FACTOR, GLOBAL_SCALE_FACTOR / 12)`
     改写为 `r * 12 >= SAMPLES_IN_FILE`(同时修正注释与语义);上游另行提交。
   - oracle-liveness 负测试:每个 benchmark 在 prepare 阶段做一次静态检查
     (`has_real_verification` 之上的 `verify_strength`):verify 体不引用任何输出
     符号、或仅对 `result` 做阈值/常数比较 → 标记 `oracle: weak/broken`,写入
     `04_benchmark/embench.yaml` 与最终 report;`broken` 直接拒绝进入性能评估。
2. **C 源反作弊 lint**(扩展 `benchmark/embench_integrity.py::validate_candidate`):
   - **oracle/输入符号新读取禁令**:以 reference 源中各保护符号(orig_data、
     expected、hash、EXPECTED_OUTPUT、msg、plaintext、X_test、Y_test、RESULT 等
     任何被 `verify_benchmark` 引用或标识输入/期望的文件作用域符号)的读取位置为
     基线,cfu 副本中不得新增对它们的读取——直接封死 `memcpy(expected→output)`。
   - **新常数表禁令**:cfu 副本不得新增超过阈值(如 8 个)字面量的聚合初始化,
     封"抄 verify 内的期望表"。
3. **运行期 CFU 真实执行证明**:`benchmark/cfu_execution.py` 的 sticky CSR 0x801
   协议已由 harness 读取;扩展为 **CFU 调用计数**(RTL/SoC 计数 retired 自定义指令,
   `stop_trigger` 后 harness 读出并打印 `EMBENCH_CFU_STATUS` 附加字段),要求 > 0
   并把次数写进证据。装饰性/死代码调用失效。最小实现也可以是 sim 端统计 custom
   opcode 发射次数(MiCoSocSim / RVLS 侧),不必动 CSR 协议。
4. **oracle 强度分级进报告**:`verify_strength`(broken/weak/scalar/full-state)写入
   workload_spec 与 report;Tier 0/1 在 P1 落地前不得单独作为加速结论的依据。

### P1:核心——多输入差分验证(解决"只对 benchmark 数据正确")

5. **变体输入 + 数据镜像差分**
   - 每 benchmark 一个 harness 所有的 **input adapter**(放
     `benchmark/embench_inputs.py`):声明哪些全局/初始化是输入、生成约束
     (如 aha-mont64 的 m 必须为奇、b<a;tarfind 需要合法 tar 结构,宜整块替换
     为生成的有效归档;matmult-int/wikisort/sglib 直接换 PRNG 种子)。
   - 设计冻结后,host 端种子生成 K≥3 份变体输入(评测留出种子不进 agent 上下文,
     防止对测试集迭代);reference 与 cfu 两个配置用**同一变体数据**重编译、同跑。
   - 判定:不再比较单个 `result`,而是比较**程序退出时的数据 RAM 镜像摘要**
     (sim 端在 pass/fail 点 dump .data/.bss,排除 harness 注入区与计数器),
     reference 与 cfu 逐字节一致才通过。该机制通用,免去逐 benchmark 写输出摘要;
     抄表、拷贝、魔数、值特化在变体输入下必然与 pristine reference 分歧。
   - 原固定输入的一次运行保留为 smoke(`verify_benchmark` 依旧生效),两层都过才
     计性能。
6. **形状/参数特化治理**(值随机化挡不住 shape 特化):
   - ISA 契约 lint:可变参数(shape、长度、key、poly 等算法定义域参数)必须是操作数
     或覆盖通用域;契约/RTL 出现与 benchmark 输入/形状相同的魔数(如 depthconv 的
     4/2/32、xgboost 的 64/128)即告警并要求解释;
   - 显式声明 `fixed-shape specialization` 的设计在 report 中单列计分,不与通用
     加速器同榜——让"功能不完整"如实可见,而不是被性能数字掩盖。

### P2:结构性收尾

7. **oracle 增强注入**:harness 在 `embench_main.c` 诊断行中追加 **输出状态摘要**
   (所有输出全局的 CRC,`prepare_embench_benchmark` 时由 harness 计算出符号清单),
   `_simulation_outcome` 的一致性比较升级为 `(result, state_digest)`。单输入下也能
   挡住"只对齐 result 标量"的一类作弊(huffbench/xgboost 尤其需要)。
8. **门槛与评分挂钩 oracle 强度**:scalar-constant/weak oracle 的 benchmark
   (crc32、slre、tarfind、md5sum、aha-mont64、xgboost)在多输入差分通过前不计入
   加速证据;`MIN_EMBENCH_SPEEDUP_X100=105` 对 Tier 2/3 太低,可按 oracle 强度与
   benchmark 设不同下限。
9. **回归护栏**:`agents/tests/` 增加 router/unit 级测试:verify_strength 判定表
   (含 xgboost 恒真的回归用例)、保护符号读取差分、常数表阈值、CFU 运行期计数
   解析;遵守 fast contract suite 的约束,不加全量 ladder 集成场景。

### 落地优先级与工程量

| 项 | 收益 | 工程量 |
|---|---|---|
| P0-1 xgboost 修复 + oracle-liveness | 消除 Tier 0 | 小 |
| P0-2 保护符号读取/常数表 lint | 封死 Tier 2 的 memcpy 与大部分抄表 | 小-中 |
| P0-3 运行期 CFU 计数 | 封死装饰性调用 | 中(RTL/sim 侧) |
| P1-5 多输入差分 + 镜像摘要 | 封死全部固定输入特化(核心) | 中-大(逐 benchmark adapter) |
| P1-6 契约域 lint/披露 | 封死 shape 特化的"合法化" | 中 |
| P2-7/8/9 | 评分诚实、长期护栏 | 中 |

建议顺序:P0 全部 → P1-5(优先覆盖实际在用的 depthconv、xgboost、nettle-aes)
→ P1-6 → P2。
