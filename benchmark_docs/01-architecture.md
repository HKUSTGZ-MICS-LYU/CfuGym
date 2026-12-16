# 01 · 对标与架构取舍

[总览](README.md) · [协议示例](02-contracts.md) · [实施顺序](06-migration.md)

## 1. 三个上游分别解决什么问题

本次核对上游官方指南和源文件，链接指向公开版本，未在本仓库引入上游代码或运行其镜像。实现时锁具体提交、镜像 digest 和许可证；`main` 链接不能充当实验版本。

| 上游及依据 | 实际做法 | 我们采用 / 不采用 |
| --- | --- | --- |
| SWE-bench [评测指南](https://github.com/SWE-bench/SWE-bench/blob/main/docs/guides/evaluation.md) · [判分代码](https://github.com/SWE-bench/SWE-bench/blob/main/swebench/harness/grading.py) | `instance_id`、`model_name_or_path`、`model_patch` 即可离线评测；完整解决要求原失败测试修好且原通过测试不回退。指南特别提醒更换补丁时旧 run 缓存可能被复用。 | 保留预测文件入口、修复与回归双检查。收卷后按内容寻址，不用 `run_id` 证明提交相同；交付不局限于 Git diff。 |
| 北大 [HWE-Bench](https://github.com/pku-liang/hwe-bench) · [Agent 配方](https://github.com/pku-liang/hwe-bench/blob/main/docs/agents.md) · [verify_bridge](https://github.com/pku-liang/hwe-bench/blob/main/hwe_bench/harness/harbor/verify_bridge.py) | 按 PR 准备镜像、生成 Harbor 任务，Agent 运行后收集 `model_patch.diff`；Harbor 占位奖励不是分数，另由 evaluator 复评。桥接器检测重复实例，只为非空补丁写预测行。 | 采用“运行与评分分离”；独立保存计划样本表，空交卷不从分母消失。CFU 主要复用重工具链层，按题注入工程，不为每道同平台题复制整套工具。 |
| Harbor / Terminal-Bench [任务格式](https://docs.harborframework.com/tasks/overview) · [分离验证器迁移指南](https://github.com/harbor-framework/terminal-bench/blob/main/docs/SEPARATE_VERIFIER_CONVERSION.md) | `instruction.md` 独立于环境与测试。`separate` 模式通过顶层 `artifacts` 转移约定路径，在新环境验证，测试镜像自带依赖。 | 首选复用 Agent 适配与任务运行；只传题目批准的产物，不沿用求解环境。新容器中执行候选仍有风险，不能把它写出的奖励当可信判决。 |

## 2. 决策：薄评测核 + 可换运行器

**不用从零写 Agent 框架，也不把 Harbor 的任务格式当内部数据库。** 第一版提供纯文件离线入口和本地 OCI 执行后端；上线 Agent 优先试用 Harbor。外部运行器解决 CLI 安装、会话和任务调度；本项目只保有题目版本、提交规范、隔离策略验证、复评、结果与 CFU 特有的证据。两种入口不能各写一套 grader。

| 模块（拟建） | 唯一责任 | 不得依赖 |
| --- | --- | --- |
| `cfubench/contracts/` | 解析任务、批次、回执和结果；版本校验、规范编码 | LangGraph、LLM SDK、EDA、容器服务 |
| `cfubench/controller/` | 排样本、管预算、冻结、分发复评、签发结果、汇总 | 某一 Agent 的阶段、`sim.yaml`、CFU 状态字段 |
| `cfubench/backends/` | 受限环境生命周期、资源计量、只读快照导出，首个实现选 OCI | 评分公式、提示词策略 |
| `integrations/` | `predictions`、通用 CLI、Harbor、原 Agent 导出桥 | 私有用例、签名密钥、改分能力 |
| `suites/<suite>/` | 每类任务的公开工程生成器、输入输出协议、受信评分规则和对照样例 | Agent 供应商、调度方式 |
| 私有制品库（仓库外） | 隐藏数据、参考产物、裁判镜像与发布清单；按权限分发 | 求解环境的读写挂载 |

主控只加载维护者登记并锁版本的规则。第三方任务可以声明已批准的执行配置和比较器；**不能**通过任务字段让主控导入任意 Python 包或在宿主机拼 shell。新领域先尽量用现有 `argv → stdout`、文件比较接口，确有新语义再增受审查的评分插件。

### Harbor 的接入闸门

用同一微型题做一次适配试验：导出题面、环境和固定交付路径；冻结后，用独立采集器校验实际文件；将 Harbor trial 对应到预分配样本，送入同一离线评测入口。**验收**：非空/空提交、超时、重复 trial 和断网测试与本地一致，候选摘要相同。若只能得到 Agent 自写的 diff、不能确认网络限制或冻结时序，则按外部离线提交接收，标记 `external`，不认证在线预算；不要为迁就后端降低正式赛道要求。

## 3. 从 CfuGym 的真实边界拆分

| 现有入口 | 迁移决定 |
| --- | --- |
| [流程拓扑](../agents/cfu_design_agent/flow/wiring.py)、[实现分派](../agents/cfu_design_agent/stages/implement/__init__.py) | 现有流程含 profile、分析、ISA、实现、验证、回退。都属于参考解法，不是题目接口。工具模式和无工具模式仍有各自调用路径。 |
| [阶段提交](../agents/cfu_design_agent/runtime/stage_executor.py)、[交付事务](../agents/cfu_design_agent/stages/implement/delivery.py) | 复用“声明与独立校验分开”“失败不部分生效”的语义；不把 `submit_stage`、诊断文法或阶段重试暴露给所有参赛者。 |
| [可见性策略](../agents/specs/agent_access_policy.yaml)、[源码视图](../agents/cfu_design_agent/runtime/source_visibility.py) | 目前约束受控工具。通用 shell 不经过这些函数；迁移为**构建时生成公开工程**和收卷时白名单校验，原逻辑留给参考 Agent。 |
| [Embench 适配](../agents/cfu_design_agent/benchmark/embench.py)、[完整性](../agents/cfu_design_agent/benchmark/embench_integrity.py)、[验证阶段](../agents/cfu_design_agent/stages/verify/software.py) | 放在 CFU 赛道侧。先以固定候选做新旧对照，后抽成只接收任务和候选的服务，不在 controller 中调用整张图。 |
| [RTL 快照](../agents/cfu_design_agent/runtime/rtl_snapshot.py)、[性能来源](../agents/cfu_design_agent/runtime/provenance.py) | 通用化“成绩绑定输入和实物”的不变量；具体的 ROM、ELF、仿真和综合匹配仍由 CFU 实现。 |
| [实验统计](../agents/experiments/harness/metrics.py)、[历史采集](../agents/experiments/harness/collection.py) | 复用独立采样和预算的区分。旧 `complete`、历史字段回退不是新判题规则；旧报告只读，不从日志推导新成绩。 |

与[已有路线图](../docs/cfugym_opensource_and_research_roadmap.md)的差别：先解决“拿到答案后谁都能重判”，不是先定义 `env.step()`、MCP 或新一轮节点切分。完成标准是第二个完全非硬件套件无需改主控，第三个 Agent 无需改任何判题代码。
