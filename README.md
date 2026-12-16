# CfuGym-Bench

面向 coding agent 的软硬件协同评测项目。第一条赛道是 **RISC-V 自定义功能单元（CFU）优化**：给定一个 C 工作负载和固定的处理器平台，提交硬件设计与调用它的软件，检验结果是否正确、执行周期是否减少、硬件代价是多少。

**当前处于迁移期。** 仓库已有 VexiiRiscv/MiCo 平台、工作负载、CFU 校验模块和一套可选的 LangGraph 参考解法。通用沙盒、外部 Agent 接入和独立复评 CLI 仍在[实施计划](benchmark_docs/06-migration.md)中。现有 Agent 的工具权限不是任意 shell 的安全边界。

## 从哪里开始

| 目标 | 入口 |
| --- | --- |
| 看一道真实的 CFU 任务 | [六个自定义工作负载](benchmarks/custom/README.md) · [汉明距离搜索源码](benchmarks/custom/src/popcount-hamming/popcount_hamming.c) |
| 使用现有检查，不启动 Agent | [可独立导入的模块](agents/README.md) |
| 了解怎样提交、重放和判分 | [协议草案与可手算的修复题](benchmark_docs/02-contracts.md) · [CFU 赛道设计](benchmark_docs/05-cfu.md) |
| 复现旧实验 | [参考 Agent 手册](agents/LEGACY.md) · [实验配置](agents/llm_configs/README.md) |
| 参与迁移 | [设计总览](benchmark_docs/README.md) · [沙盒边界](benchmark_docs/03-sandbox.md) · [开发约定](AGENTS.md) |

## 一分钟离线检查

在仓库根目录用 Python 3.10+ 运行。无需模型、LangGraph、硬件工具链或子模块。这个例子只检查一份声明及一行模拟的状态记录，不会执行候选程序。

```bash
python3 -S - <<'PY'
from agents.cfu_design_agent.runtime import declaration
from agents.cfu_design_agent.benchmark import cfu_execution

error = declaration.implementation_submit_error({"design_type": "draft"})
print(error)
record = cfu_execution.parse_status(
    "EMBENCH_CFU_STATUS benchmark=demo flags=0 protocol=sticky_csr_801_v1"
)
print(record["benchmark"], record["ok"])
PY
```

预期第一行指出草稿缺少 `unimplemented` 清单，第二行为 `demo True`。**状态解析成功不代表正确性通过**，更不代表有加速。

## 现有 CFU 评测如何读结果

- **正确性**：候选与标量参考使用对应的输入和接口。工作负载验证、可观察结果和适用的执行状态检查共同决定结果；自测和编译通过都不够。
- **性能**：用未插桩的 `reference` 和 `cfu` 仿真周期计算加速比。`profile` 只用于找热点。当前 Embench 协议为 `cold_single_invocation_v2`，不和旧协议混排。
- **成本**：区分独立 CFU 和整 SoC，记录目标与工具参数。Yosys 综合估计不能替代 Vivado 实现结果。历史成绩只适用于当时的设计与构建产物。

## 硬件开发与上游

只在需要构建硬件或运行软件工作负载时初始化对应子模块。`git submodule status` 可查看固定版本；已有本地修改时先检查各子模块的 Git 状态。构建需要 JDK、sbt、SpinalHDL 和与任务匹配的 RISC-V 工具链，详细流程见[验证指南](skills/cfu-designer/references/validation-flow.md)。

- [MiCo 集成](README_MICO.md) · [BNRV SoC](README_BNRV_SoC.md) · [CFU 设计方法与模板](skills/cfu-designer/SKILL.md)
- [VexiiRiscv 上游文档](https://spinalhdl.github.io/VexiiRiscv-RTD/master/VexiiRiscv/Introduction/) · [许可证](LICENSE)
