# CFU 检查模块与参考 Agent

这里有两类代码：可单独使用的 CFU 检查，以及复现旧实验的求解器。**新任务不需要使用旧流程、长 Prompt 或模型 API。** 通用沙盒尚未实现，接入方案见 [Agent 与 Prompt 设计](../benchmark_docs/04-agents.md)。

## 不启动 Agent

从仓库根目录按模块导入；普通包导入不会构建 LangGraph 或加载整套提示。最小示例见[首页](../README.md)。

| 用途 | 模块 | 边界 |
| --- | --- | --- |
| `complete` / `draft` 声明一致性 | [runtime/declaration.py](cfu_design_agent/runtime/declaration.py) | 仅标准库。声明合法不表示文件合规或设计完成。 |
| 解析 CFU 状态 | [benchmark/cfu_execution.py](cfu_design_agent/benchmark/cfu_execution.py) | 仅标准库。检查记录、协议和错误标志，不认证记录来源。 |
| 工作负载与完整性 | [benchmark/embench.py](cfu_design_agent/benchmark/embench.py) · [embench_integrity.py](cfu_design_agent/benchmark/embench_integrity.py) | 需要 PyYAML。使用原有工程布局与测量协议。 |
| 硬件约束、快照与成绩归属 | [硬件检查](cfu_design_agent/runtime/hardware_integrity.py) · [RTL 快照](cfu_design_agent/runtime/rtl_snapshot.py) · [性能来源](cfu_design_agent/runtime/provenance.py) | 可不加载求解器导入；实际验证仍需配套工作区、配置和证据。 |

下面只读取测量参数，无需运行仿真：

```bash
python3 -c 'from agents.cfu_design_agent.benchmark import embench; print(embench.measurement_parameters())'
```

## 复现旧解法

[固定流程](cfu_design_agent/legacy/graph.py)和[完整 Prompt](cfu_design_agent/legacy/prompts.py)是可选参考实现。`flow/`、`stages/`、`state/` 和部分 `runtime/` 仍服务于它。原模块名和 `build_graph`、`run_agent` 保留兼容；显式使用时需要原依赖。旧的 `submit_stage` 是阶段提交，[交付审计](cfu_design_agent/stages/implement/submission.py)也不等于最终判分。

已配置原 `mico_env` 的开发者可查看帮助或运行离线契约测试：

```bash
conda run -n mico_env python3 agents/run_cfu_agent.py --help
conda run -n mico_env python3 -m unittest agents.tests.test_module_layout agents.tests.test_stage_executor
```

启动旧 CLI 前先读[参考手册](LEGACY.md)和[访问策略](specs/agent_access_policy.yaml)。它默认可以应用补丁并执行命令；`--dry-run` 仍会在 `agents/generated/runs/<run_id>/` 写入记录。仅编辑单次运行的设计副本，不改跟踪的模板或平台。不要把旧 CLI 当作处理任意不可信提交的隔离环境。
