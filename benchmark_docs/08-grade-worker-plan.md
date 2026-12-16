# 08 · P3 洁净 Zone B 评分系统（`grade`）实施计划

> 本文面向接手实施 P3（容器化洁净 `grade` 系统）的开发/编码 Agent。先完成前置小修（P2 收尾），再按阶段落地 Zone B 容器化评测 + Zone J 宿主机独立裁决，与 [03-sandbox.md](03-sandbox.md)、[05-cfu.md](05-cfu.md)、[07-platform-mounts.md](07-platform-mounts.md) 保持严格一致。

---

## 0. 当前状态与前置收尾（先用 1 个小 commit 清理）

P1（只读平台快照）与 P2（不可变 OCI 工具链镜像 + 离线公共 `selftest`）已在 `73cef6c1` 闭环。在开始 P3 主体前，先顺手修复 `73cef6c1` 审核发现的 3 个小边角问题：

1. **[`cfubench/client/selftest`](../cfubench/client/selftest)**（L120–L121）：在 `if REPO.exists(): shutil.rmtree(REPO)` 前先调用 `writable_tree(REPO)`，避免前次 staging 中途中断留下 `0o555` 只读目录导致 `PermissionError`。
2. **[`cfubench/opencode.py`](../cfubench/opencode.py)**（L27–L33, L179–L181）：`_docker_remove()` 捕获 `(OSError, subprocess.SubprocessError)` 做 best-effort 清理，避免 `finally` 阶段 Docker daemon 异常掩盖原始错误或跳过 `agent.json` 写入。
3. **[`cfubench/image_build.py`](../cfubench/image_build.py)**（L60）：读取 `iidfile` 后判空（`if not image_id: raise ValueError(...)`）；并在上述改动后重新运行 `python3 -m cfubench.image_build` 产出匹配最新 `platform.manifest.json` digest 的镜像。

---

## 1. 核心架构：Zone B（无网容器执行）与 Zone J（宿主机独立裁决）分离

### 设计原则
- **复用同一张不可变 P2 镜像**：不把评分脚本、隐藏验证器或 `agents/` 打包进公开的 Zone A 镜像；`grade` 启动 Zone B 时按不可变 `image_id` 启动同一张镜像，并通过只读 bind mount 临时挂载宿主机评分工作器脚本（`/opt/cfubench-grade:ro`）与本次评测的只读输入包（`/grade/input:ro`）。
- **彻底消除 Zone A / Zone B 工具链漂移**：Zone A（`run --image`）与 Zone B（`grade --image`）使用同一张 Ubuntu 24.04 + GCC 13.2/picolibc + OpenJDK 21 + sbt 1.10.0 + Verilator 5.020 + Yosys 0.33 + Amaranth 0.5.10 镜像。
- **不把不可信候选代码带到宿主机执行**：候选 Scala、Amaranth Python（含 `exec()`）、Verilog、C 源码的编译、RTL 生成、仿真和 Yosys 综合全部在**断网、只读根文件系统、无特权、带资源配额的 Zone B 容器**内完成；宿主机（Zone J）**绝不执行**候选代码。
- **Zone B 只产观测，Zone J 独立裁决**：容器内 `grade_worker` 仅负责编译、仿真、Yosys 统计并输出原始观测 JSON + 冻结 RTL 产物到 `/grade/out`；宿主机读取 `/grade/out` 独立执行全部判定逻辑与出分。
- **为 [05-cfu.md](05-cfu.md) hidden-input 赛道预留边界**：报告显式标注 `verifier_isolation: "in_process"`（Embench 现有验证方式），并将 `observations.json` 与裁决器解耦，后续接入外部输入/外部比对任务无需重写容器执行层。

### 职责划分

| 组件 | 运行位置 | 权限 / 挂载 | 职责 |
| --- | --- | --- | --- |
| **Controller / Stage Prep** | 宿主机 | 读写 `agents/generated/cfubench/<run-id>/` | `runs.replay(root)` 验签、校验 `platform.manifest_digest` 与 `image_digest`、执行静态准入检查（`admit` 同等规则，不执行候选代码）、恢复隐藏 `verify_benchmark` 与私有驱动（如 `huffbench_harness.c`）、构造 `/grade/input` |
| **Zone B Worker** (`cfubench/worker/grade_worker.py`) | 不可变 OCI 容器（`--network none`、`--read-only`、`--cap-drop ALL`、`--security-opt no-new-privileges`、`--user uid:gid`、`--pids-limit`、`--memory`、`--cpus`） | `/grade/input:ro`、`/opt/cfubench-grade:ro`、`/grade/out:rw`、`/scratch:rw`、`/home/agent:rw` | 在 `/scratch` 内依次执行：`reference` 构建与仿真 → `cfu` 硬件（Amaranth 发射 / `MiCoSocGen` / `GenAgentCfu`）→ `cfu` 软件构建与仿真 → Yosys 独立综合统计 → 写出 `/grade/out/observations.json` 与冻结 RTL（若需 Vivado） |
| **Zone J Judge** (`cfubench/judge.py` 或 `grading.py` 扩展) | 宿主机 | 只读 `/grade/out`、写 `bench_<uuid>.json` | 校验容器退出态/超时/输出完整度、解析 `CFU_AGENT_PROFILE` / `EMBENCH_VERIFY_*` / `EMBENCH_CFU_STATUS`、独立比对 `reference.result == cfu.result`、计算 `reference_cycles * 100 // cfu_cycles >= 105`、校验 Yosys `num_cells <= max_yosys_cells`；Vivado 后端校验冻结 RTL 后提交宿主机 `vivado_slots` |

---

## 2. 接口与数据契约

### 2.1 CLI 接口（渐进切换，与 `--trusted-local` 并行）
在 [`cfubench/__main__.py`](../cfubench/__main__.py) 的 `grade` 子命令中：
- 保留现有 `--trusted-local`（过渡对照用），新增互斥执行模式：
  - `--image <ref>`：指定用于 Zone B 的不可变镜像（若 `task.json` 已记录 `platform.image_digest`，默认强制校验一致；若任务由 `prepare` 或 bwrap `run` 产生而无 `image_digest`，则校验该镜像的 `cfubench.platform.manifest_digest` 标签等于 `task.json` 的 `platform.manifest_digest`）。
  - `--grade-timeout <sec>`（默认如 `3600`）：容器级总 wall-clock 限制，区分各子步超时与容器总超时。
  - `--allow-platform-drift`：仅本地调试允许跳过 manifest/image 漂移校验（报告中显式标记 `platform_drift_allowed: true` 并降级 `trust`）。
- 要求 `--trusted-local` 与 `--image` **二选一必传**（不能静默回退到宿主机执行）。

### 2.2 `/grade/input` 只读输入包（宿主机生成，不依赖 `agents/` 进入容器）
宿主机在本次 evaluation 的私有临时目录下生成 `input/` 并以 `:ro` 挂入 `/grade/input`：
```text
/grade/input/
  job.json              # task, hw_lang, cost_backend, target_frequency_mhz, max_yosys_cells,
                        # eda_timeout, step_timeouts, extra_support_c (如 huffbench_harness.c),
                        # c_defines, expected_design_files, export_soc_rtl (bool)
  design/               # 密封的候选硬件文件（AgentCfu*.scala / AgentCfuVerilog.v / AgentCfuAmaranth.py）
  reference/
    src/*.c, *.h        # 宿主机生成的原始基准源码（含已 patch 且未掩码的 verify_benchmark）
    support/*           # 含 huffbench_harness.c / huffbench.h 等私有驱动（如有）
    embench_main.c      # 由宿主 embench.instrument_embench_main() 生成（已去 warmup、含 VERIFY_DIAGNOSTIC + sticky CSR 0x801）
  cfu/
    src/*.c, *.h        # 宿主机已 restore_source() 恢复真实 verify_benchmark 的候选 C 源码
    include/cfu_intrinsics.h
    support/*
    embench_main.c      # 同上，由宿主机生成
```
> **关键点**：`embench_main.c`、所有 `embench_patchers`（含 `LocalScaleFactorPatcher`、`StatemateSymbolPatcher`、`HuffbenchPatcher`）和 `restore_source()` 全部在宿主机阶段完成。因此容器内 `grade_worker.py` **纯 Python 标准库即可运行，完全不导入 `agents/` 或 `langgraph`**。

### 2.3 `/grade/out` 容器输出包（Zone B 写，Zone J 验）
```text
/grade/out/
  observations.json     # 结构化原始观测（非最终裁决）
  logs/
    reference_sw.log
    reference_sim.log
    amaranth_emit.log   # 仅 amaranth
    soc_gen.log
    cfu_sw.log
    cfu_sim.log
    gen_agent_cfu.log
    yosys.log
  yosys/
    stat.txt
    stat.json
  frozen_soc/           # 仅 cost_backend == "vivado" 时导出，供宿主机 vivado.validate_inputs()
    MiCoSoc.v
    *.bin / *.mem ...   # MiCoSocGen 产生的全部只读 ROM/初始化数据文件
```

`observations.json` 核心字段（schema: `grade-observations/1`）：
- `schema`, `task`, `hw_lang`, `cost_backend`, `target_frequency_mhz`
- `steps`: 每个阶段（`reference_sw`, `reference_sim`, `amaranth_emit`, `soc_gen`, `cfu_sw`, `cfu_sim`, `gen_agent_cfu`, `yosys`）的 `{status, returncode, timed_out, elapsed_ms, log_relpath}`
- `reference`: `{stdout_tail, profile_cycles, verify_line, cfu_status}`（原始解析值，供 Zone J 二次复核）
- `cfu`: `{stdout_tail, profile_cycles, verify_line, cfu_status}`
- `yosys`: `{top, num_cells, num_wires, num_memories, num_memory_bits, cell_counts, stat_json_relpath}`
- `frozen_soc`: `{files: [{path, size, sha256}]}`（仅 Vivado 需要时）

### 2.4 Zone B 内独立 Yosys 综合（不依赖 `skills/`）
- 当前 [`skills/cfu-designer/scripts/yosys_cost_report.py`](../skills/cfu-designer/scripts/yosys_cost_report.py) 在 `skills/` 下，不在 P2 镜像中。
- `grade_worker.py` 内置与 `yosys_cost_report.py` **完全一致的 generic + `--flatten` 综合序列**：
  - 先用 `sbt` 跑 `GenAgentCfu --out-dir <dir>`（Spinal 使用 `AgentCfuSourceFilter` 外部 overlay；Verilog/Amaranth 传 `--agent-cfu-verilog`）；
  - 再调用镜像内 `/opt/toolchains/bin/yosys` 执行：
    `read_verilog -sv ...` → `hierarchy -check -top AgentCfu` → `proc; opt; fsm; opt; memory; opt; techmap; opt; flatten; opt; clean; check` → `tee -o stat.txt stat -top AgentCfu` → `tee -o stat.json stat -json -top AgentCfu`；
  - 由 Zone J 直接校验 `stat.json` 中的 `AgentCfu` 模块 `num_cells <= task.max_yosys_cells`（不信任容器自报的 pass/fail）。

### 2.5 Zone J 独立裁决规则（与现有评测口径严格等价）
宿主机读取 `/grade/out` 时，按以下顺序逐项裁决：
1. **静态准入先于启动容器**：沿用 `cfubench/grading.py` 的 `admit` 静态检查（路径白名单、变更域检查、`embench_integrity.validate_candidate`、`hardware_integrity_problems`、`_software_usage_check`）——任何静态违规直接判 `invalid`，**根本不启动 Zone B 容器**。
2. **容器/基础设施异常区分**：容器 OOM / 被杀 / 缺失 `observations.json` / `reference_sw` 或 `reference_sim` 失败 → `infra_error`（绝不误判为 candidate 失败或通过）。
3. **仿真正确性与性能裁决**：
   - 必须同时满足：
     - `reference_sim` 成功、`verify == 1`、`reference_cycles > 0`；
     - `cfu_sim` 成功、**未超时**、`verify_line.pass is True` 且 `verify_line.verify == 1`；
     - **`cfu.verify_line.result == reference.verify_line.result`**（独立比对结果值，防止只打印假 PASS 或改写结果）；
     - **`EMBENCH_CFU_STATUS` 必须存在且 `flags == 0`、`protocol == "sticky_csr_801_v1"`**（防止忽略非法指令/异常状态）；
     - 校验 `cfu_cycles > 0`。
   - 加速比判定：沿用 `gates.MIN_EMBENCH_SPEEDUP_X100`（`reference_cycles * 100 // cfu_cycles >= 105`）。
   - **保留诊断性 cost**：若正确但 `speedup < 1.05x`（`speedup_floor`），仍记录 Yosys/Vivado 诊断成本，但最终状态必为 `failed`（`reason: "speedup_floor"`），永不升级为 `passed`。
4. **成本裁决**：
   - Yosys 后端：Zone J 直接解析 `/grade/out/yosys/stat.json` 校验 `num_cells <= task.max_yosys_cells`（并做路径防穿越检查，拒绝 symlink/绝对路径）。
   - Vivado 后端（两段式）：
     1. 必须先通过容器内 Yosys 预检；
     2. 宿主机对 `/grade/out/frozen_soc/` 逐文件做常规文件 + 非 symlink + hash 校验，并调用现有 [`agents/cfu_design_agent/runtime/vivado.py`](../agents/cfu_design_agent/runtime/vivado.py) 的 `validate_inputs()` 拦截 simulator RTL / 非法 `$readmem` / 越界 `` `include ``；
     3. 通过宿主机 `resource_slots.acquire(..., 'vivado', ...)` 槽位池运行 Vivado，写入最终 PPA 门控结果。
5. **报告元数据与信任等级**：
   - `bench_<uuid>.json` 记录：`platform`（含 `manifest_digest` 与实际使用的 `image_digest`）、`worker_mode: "docker-zone-b"`、`verifier_isolation: "in_process"`、`trust: "isolated-local-container"`（与 `--trusted-local` 的 `"local-development"` 区分；若传 `--allow-platform-drift` 则降级并标明）。

---

## 3. 分阶段实施顺序

### Step 1 · P2 收尾修复（小 commit）
- 修复 `selftest` L121、`opencode.py` `_docker_remove`、`image_build.py` 空 `iidfile` 校验，补单测并重建 P2 镜像。

### Step 2 · 实现 `cfubench/worker/grade_worker.py` 与宿主机 `docker_grade` 调度（Yosys 闭环）
- 新增：
  - `cfubench/worker/grade_worker.py`（纯标准库，镜像外只读挂载 `/opt/cfubench-grade/grade_worker.py`）：
    - 复用与 `selftest` 相同的缓存 seeding（`/opt/toolchains/cache` → `/home/agent`）和 `/platform/repo` → `/scratch/repo` 拷贝（带 `writable_tree`）；
    - 注意：`reference` 使用默认 tracked scaffold，**不启用** `AgentCfuSourceFilter` 和 `--agent-cfu-verilog`；`cfu` 按语言选择 `AgentCfuSourceFilter`（Spinal）或 `--agent-cfu-verilog`（Verilog/Amaranth）；
    - 复用同一份 `/scratch/repo` 的 `sbt` 编译缓存，降低 `reference` → `cfu` → `GenAgentCfu` 的重复编译开销；
    - 严格使用绝对路径传 `--load-elf` / `--agent-cfu-verilog`，各步骤独立 watchdog 超时，日志截断与完整日志落盘分离。
  - `cfubench/docker_grade.py`（或拆入 `grading.py` + `judge.py`）：
    - 宿主机准备 `/grade/input`（复用 `embench.py` 的 patchers + `instrument_embench_main` + `restore_source`）；
    - 校验 `platform.manifest_digest` 与 `image_digest`（单次 `docker image inspect` 拿到不可变 `image_id` 启动容器）；
    - 启动断网只读容器，挂载 `/grade/input:ro`、`/opt/cfubench-grade:ro`、`/grade/out:rw`、`/scratch:rw`、`/home/agent:rw`；`finally` 保证 `docker rm -f` 清理；
    - Zone J 解析 `/grade/out` 产出与既有字段兼容的 `bench_<uuid>.json`。
- 接入 CLI：`python3 -m cfubench grade <run-id> --image <tag-or-id>`。

### Step 3 · Vivado 两段式接入
- 当 `task.cost_backend == 'vivado'` 时，`job.json` 置 `export_soc_rtl: true`，Zone B 在 `MiCoSocGen` 后把完整 `MiCoSoc.v` + ROM 数据文件冻结到 `/grade/out/frozen_soc/`；
- 宿主机 Zone J 在 Yosys 预检通过后，先校验文件非 symlink + hash + `vivado.validate_inputs()`，再走现有 `vivado` 执行器与 `vivado_slots` 池。

### Step 4 · 验证与负向测试（上线闸门）
1. **离线单元测试**（新增 `agents/tests/test_grade_worker.py`，不调真 Docker/LLM，保持 fast contract suite ≤ 30s）：
   - 容器命令构造验证：`--network none`、`--read-only`、`--cap-drop ALL`、`--security-opt no-new-privileges`、`--user`、`/grade/input` 只读挂载、按不可变 `image_id` 启动、`finally` 容器清理；
   - 漂移拦截：`task.json` 的 `image_digest` / `platform.manifest_digest` 与目标镜像不一致时拒绝执行；
   - Zone J 裁决表全覆盖：正常 `passed`、`speedup_floor`（保留诊断 cost 但判 `failed`）、`result_mismatch`、`cfu_status_missing`、`cfu_execution_error`、伪造 `EMBENCH_VERIFY_PASS` 文本但无匹配 `result`/非零退出、`yosys_cell_budget` 超限、容器超时/无 `observations.json` 判 `infra_error`、symlink 越界 `/grade/out/yosys/stat.json` 拦截；
   - `grade_worker.py` 单元测试：构造假 `input/` + stub 命令验证 `reference` / `cfu` / `GenAgentCfu` / `yosys` 参数和 `observations.json` 结构。
2. **真容器端到端对照实验**（在有 Docker + `mico_env` 的宿主机执行并记录证据）：
   - **阳性对照**：`crc32` 覆盖 `spinal`、`verilog`、`amaranth` 三种语言，加上 `huffbench`（私有驱动）、`statemate`（符号 patch）和 1 个含浮点/`printf` 任务；
   - **阴性对照**：故意破坏正确性、故意降速 `<1.05x`、故意不调 CFU、故意超 Yosys cell 上限、候选代码尝试写 `/grade/input` 或连网、冷重放两次确认周期与裁决完全一致；
   - 与 `--trusted-local` 对比结果并记录任何因 `picolibc` vs `newlib` 导致的基线周期差异。

---

## 4. 关键避坑提醒（给实施 Agent）

- **切勿在 `grade_worker.py` 里导入 `agents.*`**：镜像内没有 `agents/` 也没有 `langgraph`，`grade_worker.py` 必须纯 Python 3.12 标准库自包含。
- **切勿将宿主机 `agents/generated/runs/` 直接挂进 Zone B**：Zone B 只能看到本次 evaluation 的 `/grade/input`、`/grade/out`、`/scratch`、`/home/agent`，不能看到历史 run 或其他样本。
- **所有从 `/grade/out` 读取的路径必须防 symlink 穿越**：Zone B 跑过不可信候选代码后，`/grade/out` 属于**不可信输出目录**！宿主机 Zone J 读取 `observations.json`、`stat.json` 和 `frozen_soc/*` 时必须用 `O_NOFOLLOW` / `os.lstat` 验证非 symlink、普通文件、大小有上限（防日志/JSON 炸弹）。
- **保持现有 `agents/tests/` 兼容**：不要破坏 `--trusted-local` 路径和既有测试的 patch points；新增容器化 `grade` 测试独立成文件（如 `agents/tests/test_grade_worker.py`）。
- **完成后同步文档**：更新 [07-platform-mounts.md](07-platform-mounts.md)（P3 状态）与 [pilot.md](pilot.md)（`grade --image` 用法及 `trust` 字段说明）。
