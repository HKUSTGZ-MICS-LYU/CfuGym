# 02 · 任务、提交和结果协议 v0.1（提案）

[总览](README.md) · [信任边界](03-sandbox.md) · [Agent 接入](04-agents.md)

## 1. 发布一次，运行多次

一个任务是一组冻结的输入、允许交付的文件和可执行的验收规则。一个批次在运行前列出所有样本。一次样本最多有一个最终提交；同一提交可以复评多次。**复评不再调用模型。**

```text
作者工作区（不整体打包）                发布端（与 Agent 隔离）
tasks/<id>/task.json                  release.lock.json      版本、依赖、摘要、签名
           instruction.md             judge/<id>/            规则、隐藏输入、预期
           workspace/                 controls/<id>/         正例、负例、回归对照
           public_tests/              batches/<batch>/       计划样本、回执和结果
```

`task.json` 是本项目的公开格式，不是 Harbor TOML。样例如下，运行配置名由发布锁解析，不能引用浮动镜像标签。v0.1 只支持**确切相对路径的普通文件**，暂不支持目录通配、删除、重命名和文件模式变更。

```json
{
  "schema": "task/1",
  "id": "smoke/overlap",
  "version": "1.0.0",
  "instruction": "instruction.md",
  "workspace": "workspace",
  "public_tests": "public_tests",
  "environment": "python312-offline",
  "judge": "int-stdout/1",
  "deliverables": [{"path": "overlap.py", "required": true, "max_bytes": 8192}],
  "limits": {"solve_s": 300, "grade_s": 30, "cpu": 1, "memory_mib": 512, "pids": 64, "disk_mib": 128},
  "score": {"rule": "all-required/1", "require_change": true}
}
```

- **发布锁**固定公开包文件清单、基线树、上游 commit 和递归 gitlink、依赖、构建参数、各镜像 digest、裁判版本、策略版本、用例集承诺和评分规则。私有低熵预期不能逐条公开哈希；用带秘密随机盐的整包承诺。`task_digest` 为锁中该任务规范记录的 SHA-256，不包含签名和摘要自身。版本号不可重绑。
- **批次计划**固定任务锁摘要、赛道、Agent 配方及版本、预算、重复数、样本顺序/种子和重试策略。`sample_id` 由主控预分配，重试另加 `attempt_id`；不允许提交者重选样本。Agent 或自定义提示变更生成新配方，题面、基线、执行环境、用例和规则变化则发新任务版本。
- **校验**：JSON UTF-8，拒绝重复键、未知字段/版本、非法类型和超上限资源。摘要对象使用 RFC 8785 规范 JSON；v1 数值限安全整数，分数、比值由原始整数推导。所有文件哈希按原始字节计算，不规范化换行。发布时校验引用、可复建性和许可证；不能证明可分发的资产仅发构建说明。

## 2. 一道可手算、可自动测试的题

以下是公开的**协议测试向量**，刻意展示答案，不作为隐藏榜单题。题面全文：

> 修复 `overlap.py`，输出两个半开整数区间 `[a,b)` 与 `[c,d)` 的交集长度。输入是四个命令行整数，范围为 −10⁹ 到 10⁹，且 a≤b、c≤d。只输出一个十进制整数和换行。示例：`python3 overlap.py 0 2 2 5` 应输出 `0`。只收取 `overlap.py`，结束进程即可交卷。

基线文件为以下四行（LF，末尾一个换行，89 字节）：

```python
import sys

a, b, c, d = map(int, sys.argv[1:])
print(max(0, min(b, d) - max(a, c) + 1))
```

离线输入可兼容 SWE-bench 三字段，`--release` 与 `--batch` 由评测方指定，不能从行内路径加载任务。该例批次每题仅一个样本；多重复批次另附显式 `sample_id`，不按行序猜测。

```jsonl
{"instance_id":"smoke/overlap","model_name_or_path":"fixture/gold","model_patch":"diff --git a/overlap.py b/overlap.py\n--- a/overlap.py\n+++ b/overlap.py\n@@ -1,4 +1,4 @@\n import sys\n \n a, b, c, d = map(int, sys.argv[1:])\n-print(max(0, min(b, d) - max(a, c) + 1))\n+print(max(0, min(b, d) - max(a, c)))\n"}
```

| 输入 `a b c d` | 预期 | 原版 | 验证目的 |
| --- | ---: | ---: | --- |
| `0 2 2 5` | 0 | 1 | 公开，接触边界要修复 |
| `-4 2 -2 5` | 4 | 5 | 负坐标，防只改接触条件 |
| `1 1 0 8` | 0 | 1 | 空区间 |
| `0 1 3 4` | 0 | 0 | 已正确的分离区间不能回退 |

裁判用锁定解释器在受限 worker 执行 `python3 -I -B /work/overlap.py a b c d`，每例独立启动，检查退出码、输出上限及精确 stdout。预期比较在 worker 外，不导入候选模块。删掉 `+ 1` 为正例；恒返 0、删掉 `max(0, …)`、空输出均必须失败。正式修复题要求基线确实失败、正解修复且不回退；优化题用[另一组入库标准](05-cfu.md)。

## 3. 两种输入，一份回执

1. **在线**：以只读快照为准，枚举所有交付路径，不依赖 Agent 的 Git index，未跟踪文件也按规则收取。开发草稿放独立 `/scratch`，不进入提交树。**离线**：在隔离导入区对指定公开基线严格应用文本补丁，检查原文、路径和变更集，不做模糊匹配、三方合并或执行钩子。文件包也必须走同一检查。
2. 两者均比较基线、拒绝越权更改、检查必需文件、类型、字节限制及 `require_change`。按路径升序生成完整交付清单 `files`，包含未变的必需文件；可选文件缺失表示沿用基线，不代表删除。按摘要存储原始文件。禁止后端自行删掉越权部分后继续评分。
3. `candidate_digest = sha256(canonical_json(files))` 表示**解答字节**，不包括作者、时间或工具。下例为上述正例的真实清单及摘要（回执节选）。

```json
{
  "files": [{"path":"overlap.py","sha256":"sha256:6f620324a27731e927014c95d2ffea32b7818457e2de7d9c9ee71ce855a2f6c4","size":85}],
  "candidate_digest":"sha256:9f4663c7326308a3abd00c1f1799968ed94da16e81e3edd1766b5fb15bce10f3"
}
```

4. `receipt/1` 另含 `batch_id, sample_id, attempt_id, task_digest, recipe_digest, source, declaration, files, candidate_digest`；主控对规范记录签名并原子落盘。`source` 为 `managed` 或 `external`。同样本同提交重复投递返回旧回执，不同内容冲突拒绝；收卷失败也记事件，不能留下半份回执。重评以回执和内容库为准，拒绝已失效签名或摘要失配。
5. 默认不缓存判决。以后若复用确定性的中间产物，键至少包括任务、候选、执行配置、裁判、种子集、平台与工具链摘要；重放验证必须能绕过缓存。相同源码在不同题目或基线上不能互认成绩。

## 4. 结果与统计

`result/1` 每个计划样本有一条最终记录；尝试、重评与证据另存，不能覆盖旧记录。最少含 `batch_id, sample_id, evaluation_id, task_digest, receipt_digest, status, reason, resolved, metrics, evidence_digest, usage`。未形成回执时引用为 `null`。`usage` 区分求解墙钟、复评墙钟和代理实测 token；缺失为 `null`，不填 0。公开报告不含隐藏输入或完整日志。

| `status` | `resolved` | 含义与统计 |
| --- | --- | --- |
| `passed` | true | 全部必需条件同时满足 |
| `failed` | false | 答案错误、回归、编译失败、性能不达标或明确的 Agent 故障，细分 `reason` |
| `invalid` | false | 缺交、空补丁、草稿、格式错误、越权或完整性违规 |
| `timeout` | false | 求解或候选运行超预算，含阶段标记 |
| `infra_error` | null | 已归因的平台故障；未能归因先挂起复核，不自动赠送新解题机会 |

按任务先算成功比例再宏平均，同时公布计划数、实际判定数、各状态计数。未消除的基础设施缺口给出 `[已通过/计划数, (已通过+缺口)/计划数]` 的逐题区间再宏平均，不发完整排名。导入时重复或未知样本拒绝整批并定位行号；截止后缺行记缺交。正式比较要求同套任务锁、隔离等级和预算，外部解答单列。

独立重置的 `n` 次样本有 `c` 次成功，`pass@k = 1 − C(n−c,k)/C(n,k)`；`n < k` 或样本不全报不可用。例：3 次中 1 次通过，`pass@2 = 2/3`。同一会话的多次修改、重评和平台重试都不是独立样本。旧实验的 `pass@k_budget` 另列，不与该值合并。不同领域不把周期、成本和测试通过率相加。
