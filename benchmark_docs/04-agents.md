# 04 · 接入任意 coding agent，不规定解题流程

[总览](README.md) · [任务与回执](02-contracts.md) · [安全要求](03-sandbox.md)

## 1. 接入只需要什么

**最小接口是一段题面、一个当前目录和一个结束信号。** Agent 在 `/work` 自由读、改、编译、写测试、并行探索；临时文件放 `/scratch`。平台不解释对话，不解析最终总结作为补丁，不要求特定的工具调用序列。测试、收卷和复评各自有明确责任。

| 接入方式 | 适合对象 | 需要实现的部分 |
| --- | --- | --- |
| `predictions` | 手写补丁、第三方平台、历史输出 | 提供定位到任务版本的补丁或文件；可复评质量，不能认证求解时间与工具权限 |
| `exec` | 非交互 CLI、脚本、容器内 SDK 包装器 | 配置固定可执行文件和参数、题面输入方式、退出码；可完全不懂本项目 API |
| `harbor` | 已有 Codex、Claude Code、OpenHands 等适配 | 复用上游配方，导出公开任务，绑定 trial 到样本；必须通过[运行器验收](01-architecture.md) |
| `legacy-cfu` | 仓库原 LangGraph 解法 | 先从最终 workspace 导出合法文件，按外部答案重评。独立迁到公开视图后才可申请同组比较 |

### 通用 CLI 配方示例（提案，不是某家 CLI 的真实参数）

```json
{
  "schema":"recipe/1",
  "id":"team-a-cli",
  "adapter":"exec",
  "argv":["/opt/agents/team-a/run", "--non-interactive"],
  "cwd":"/work",
  "prompt_input":"stdin",
  "finish":"on_success_exit",
  "network":"model-proxy-only",
  "prompt_profile":"bare"
}
```

主控从已审查的配方目录解析程序和镜像，不接受任务中夹带的宿主命令。题面以 UTF-8 经 stdin、只读文件或一个独立 argv 参数传递，不经 shell 插值。工具版本、模型 ID、可见系统提示/附加指令摘要、插件、推理配置和权限策略进配方锁；客户端内部不可见项标 `unknown`，不得声称完整复现。模型代理负责计量，不能计量的配置只能参与墙钟组。

## 2. 三种交卷体验，共用一个收卷器

- **默认：退出即交。** 受管程序在截止前正常退出 0，主控收取当前文件。无需 `git commit`、生成 diff、说“完成”或调用工具。退出 0 不代表答对；无有效变更记 `invalid`。非零退出且未封存为 `failed/agent_exit`，到期无封存为 `timeout`，不能把半成品自动打成成功。
- **可选：显式交卷。** `bench submit` 是沙盒内的窄接口，只发出本样本的结束请求，不接受任意文件路径或判分参数。主控按自己持有的任务锁冻结当前内容。一次最终请求即结束，迟到的写入、退出和请求都不改变它。可有摘要和 `complete/draft` 声明，默认 `complete`；`draft` 可留档但不得分。格式/范围错误可提前用公开 `bench check` 自检。
- **离线：直接交补丁。** 接受旧结果或没有受管运行环境的 Agent，同一题用同一评分器，但报告明确标记为 `external`。只有最终文件可信重判，原来的运行次数、成本或通过日志不可据此背书。

旧 `submit_stage` 是内部阶段事件，一次设计可能触发多次。桥接时**不能**每触发一次就提交，也不能从旧轨迹挑最快候选冒充最终答案。导出最后一版可识别且配套的源文件与声明；任务 ABI 不匹配时给出迁移失败原因，不擅自转成通过。

## 3. Prompt 只讲目标、约束、交付

`bare` 直接交付版本化 `instruction.md`，平台只另附固定环境说明。不自动拼接仓库内研究笔记、旧 `SYSTEM_PROMPT`、技能、分析报告或失败历史。例如 [CFU 样题](05-cfu.md)可以只写：

> 加速 512 位签名的最近邻搜索。对所有合法输入，保持最小距离、首个最优索引和半径内命中数正确。不得改输入、平台和计时逻辑。接口、计分门槛与公开样例见 `/task/spec.md`。只交 `/work/design/AgentCfuVerilog.v` 和 `/work/src/kernel.c`。可运行 `bench check`，退出即可交卷。

题面短不等于隐瞒规则。`spec.md` 必须给出完整输入域、ABI、可用工具、测试方法、资源限制和评分公式；隐藏的是样本与答案，不是约束。解法可自行决定先写 C、先写 RTL、是否 profile、是否使用子 Agent。

| 组别 | 提供内容 | 可比较的问题 |
| --- | --- | --- |
| `bare` | 同一题面与公共接口，禁额外平台提示；保留各客户端固有行为 | 哪套 Agent 系统在同预算下解决更多题？ |
| `assisted` | 固定额外材料，如教学文档或预先生成的公开 profile；材料按摘要锁定 | 这种材料是否有帮助？同模型、同 Agent 做配对对照 |
| `custom` | 自带 prompt、技能、规划、多个 Agent；全部受同一累计资源限制 | 自定义系统的最好表现，单列配方与权限 |

只比较模型时还要固定 Agent 版本、工具、提示和推理参数；使用不同 CLI 的实验应称“系统比较”。搜索权限、预算计量方式、外部提交和原框架特权视图不同均应分组，不能合池。

## 4. 建议的用户操作与验收

以下为目标 CLI，用于约束实现范围，**现在不可执行**：

```bash
cfubench validate --release demo-v1
cfubench run --release demo-v1 --task smoke/overlap --recipe fixture-edit --batch online-01
cfubench import --release demo-v1 --batch offline-01 --predictions answers.jsonl
cfubench grade --batch offline-01
cfubench replay --receipt receipts/sample-001.json --no-cache
cfubench report --batch offline-01
```

`run` 默认串起求解、收卷和复评；`import` 仅收卷。验证顺序为 noop、固定编辑脚本、只交 diff 的脚本、另一个 CLI。分别检查缺交、相同摘要、截断日志不影响评分、非零退出和超时。自动测试使用离线假客户端及固定文件，不使用真实模型密钥。真实 Agent 互通另做限额手动实验，须记录版本、网络自检、失败样本和实际消耗。
