# Embench 实验预设：Full-19 与 Mini-5

2026-12-15 · Mini-5 v1。日常迭代、模型初筛和消融预实验用 `mini`；正式对比和最终复核用 `full`。两者只改变 benchmark 集合，不改变模型、消融层、重复数或验证预算。

## 启动与续跑

在仓库根目录运行。以下命令均为离线排期，会写配置和排期文件，不调用模型、仿真或 Vivado。**去掉 `--dry-run` 才会正式运行**，请将 `trial01` 换成自己的批次标签。

```bash
./agents/experiments/run_embench19_loop_r3.sh --preset mini --dry-run trial01
./agents/experiments/run_embench19_loop_r3.sh --preset full --dry-run trial01
```

| 预设 | 选择方式 | 每模型 R=3 | 双模型计划数 | 批次名 |
|---|---|---:|---:|---|
| `full`（默认） | 自动发现整个 Embench-IoT，当前 19 项 | 57 | 114 | `emb19-vivado-sweep-r3-<标签>` |
| `mini` | 下表固定 5 项，缺项直接报错 | 15 | 30 | `emb5-vivado-sweep-r3-<标签>` |

[双模型启动脚本](../agents/experiments/run_embench19_loop_r3.sh)使用 `deepseek41-flash` 和 `qwen-4-35B`，每项独立重复 3 次，每次最多 5 次验证提交。SpinalHDL、Vivado 100 MHz、`extended`、`dev`、`explore` / `performance`、patience=5、temperature=0.7、4 路并发、单次尝试超时 10,800 秒、基础设施最多重试 2 次。计划数不含重试。

相同预设和标签续跑，不同预设使用独立目录和锁。省略标签为 `main`；旧命令仍指向原全量批次。预览也写入对应批次目录，避免用已有正式批次的标签做其他排期试验。

### 自定义模型或消融实验

[run_sweep.py](../agents/experiments/run_sweep.py)、[run_matrix.py](../agents/experiments/run_matrix.py) 和 [run_ablation.py](../agents/experiments/run_ablation.py) 共用 `--preset full|mini`。该参数放在裸 `--` 之前，与自定义 `--benchmarks` 互斥。`--layers full` 指未消融流程，和 `--preset full` 含义不同。省略两种集合参数时，sweep 默认全套，matrix 和 ablation 保留原默认列表。不同集合请用不同 `--exp-id`。

```bash
# 单模型、单层：5 × 3 = 15 个计划任务
python3 agents/experiments/run_matrix.py --exp-id mini-matrix-trial01 \
  --preset mini --models deepseek41-flash --repeats 3 --dry-run

# 单模型、五层消融：5 × 3 × 5 = 75 个计划任务
python3 agents/experiments/run_ablation.py --exp-id mini-abl-trial01 \
  --preset mini --models deepseek41-flash --repeats 3 --dry-run -- --cost-backend vivado
```

以上 Python 入口只复用 benchmark 选择，不继承双模型脚本的其他参数。专门对齐历史 57 个槽位的 [Qwen ISA 配对实验](../agents/experiments/qwen_isa_pair.py)仍固定全套。

## Mini-5 选取与权重

根据 [历史验收复核](emb19_incumbents.md)中 `retry` 口径的 DS / Qwen Accept@5 成功次数分层。每层选一项，按下列顺序交给 sweep；matrix 和 ablation 仍按自身策略排期。

| 代表项 | 主要工作负载 | DS / Qwen 成功次数（各 3 次） | 代表项数 | 权重 |
|---|---|---:|---:|---:|
| `nettle-sha256` | 哈希、位运算 | 3 / 3 | 4 | 4/19 |
| `tarfind` | 文件名查找、字符串比较 | 3 / 2 | 5 | 5/19 |
| `wikisort` | 稳定排序、不规则访存 | 3 / 1 | 3 | 3/19 |
| `xgboost` | 树模型推理、分支和表访问 | 3 / 0 | 5 | 5/19 |
| `picojpeg` | 多阶段 JPEG 解码 | 1 / 0 | 2 | 2/19 |

从 4 × 5 × 3 × 5 × 2 = 600 个分层组合中，要求两模型加权综合分各自与全套相差不超过 2 分，成功样本加速比和 CFU LUT 的加权几何均值各自相对误差不超过 15%。仅两组符合；选累计耗时较低的 `picojpeg` 方案，另一组第五项为 `statemate`。

[预设定义](../agents/experiments/harness/presets.py)中的整数是层大小，**不是重复次数**。每项仍只跑 R 次。排期 `experiment.yaml` 记录 `benchmark_preset`、`benchmarks`，Mini 另存 `benchmark_weights`。现有汇总不会自动计算下面的分层分数，也不会把 15 次运行当作 57 个独立样本。

## 复算口径与适用范围

以调度器最终采用的尝试为准，不跨基础设施重试择优。每个计划任务在前 5 次验证提交内没有完整合格候选记 0 分；否则取首次通过提交序号 `K`，并取性能最佳合格候选的实测加速比 `S` 和同一候选的 Vivado 布局布线后 CFU LUT `L`。`S = speedup_x100 / 100`。合格候选缺测量时须单列核查，不补零。

```text
CfuScore_run = 50 + 30 × clip(log2(S) / 5, 0, 1) + 10 × 4096 / (4096 + L) + 10 × (5 - K) / 4
C_b          = 该 benchmark 所有计划重复的平均分（含失败零分）
FullScore    = 所有 benchmark 的 C_b 等权平均
MiniScore    = (4 C_sha256 + 5 C_tarfind + 3 C_wikisort + 5 C_xgboost + 2 C_picojpeg) / 19
```

Accept@5 将 `C_b` 换成每项通过比例。加速比与 LUT 只对成功样本计算几何均值：每个成功样本按所属层大小加权，分母为成功样本权重之和。未跑齐计划或用 `--only` 过滤时不要报完整 MiniScore。

| 历史回算 | 全量综合分 | Mini 加权分 | 全量累计小时 | Mini 累计小时 |
|---|---:|---:|---:|---:|
| DeepSeek 4.1 Flash | 75.70 | 77.29 | 106.21 | 25.12 |
| Qwen 4 35B | 36.18 | 35.49 | 151.95 | 39.67 |

来源：[逐任务验收数据](emb19_incumbents.csv)和两批原始 `runs.csv` 的 `wall_seconds`（含重试）。合计 258.16 → 64.79 小时，减少约 74.9%；不是并发后的实际等待时间或费用承诺。两模型的加权 Accept@5 与全套一致是按历史结果分层的必然结果，不是独立验证。Mini 对首次通过率和矩阵乘加类负载代表性有限；新模型须用全套复核。若全套成员发生变化，应重新评估分层和权重。
