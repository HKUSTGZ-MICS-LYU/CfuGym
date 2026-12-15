# MiCoSocSim 并发试验版（默认关闭）

开发基于 `30923ce` 和开发开始时复制到独立工作树的本地 Agent 变更。补丁不包含原工作区已有变更。当前 Qwen 批次保持原样，不应中途启用。独立工作树未初始化硬件子模块，也没有复制密钥、模型配置或历史运行数据。

## 机制

`CFU_ISOLATED_SIM=1` 只切换通过既有策略校验、带 run_root 的 `soc_sim` 标准 sbt runMain 命令。保留 overlay settings，持有工作区锁运行 `export Runtime / fullClasspath`，复制 classes、jar、ELF 及可选 Verilog。之后释放工作区锁和 sbt shim 锁，独立 JVM 从临时目录启动 MiCoSocSim；仿真工作区、Java 临时目录、编译输入均按调用分开。输入或类路径不支持则失败，不回退到可能错误的旧设计。此隔离不是运行不可信代码的安全沙箱。

`CFU_SIM_SLOTS=2` 限制同一工作树内并发准备及执行的数量；同一批进程需使用相同值。排队不占 sbt 锁。`CFU_SIM_WALL_SECONDS=900` 是 JVM 墙钟上限（取与原命令时限的较小值），包括 Spinal elaboration、Verilator 构建与仿真，不是纯 RTL 执行时间，也不是按 benchmark 周期的看门狗。独立 JVM 复用现有进程树取消和超时回收。全局任务墙钟仍然有效。保持 `--sbt-lock`；不要直接撤锁。

命令结果 `sbt_timing` 中 `workspace_wait_seconds` 是 Agent 工作区等锁时间，`sbt_seconds` 是持锁期间（含外层 shim 等待）；隔离模式增加 `slot_wait_seconds`、`slot`、`compile_seconds`、`snapshot_seconds`、`sim_jvm_seconds`。compile 和 snapshot 在 sbt_seconds 内，不能重复相加。队列超时标注 `timeout_phase=workspace_wait/slot_wait`，按 environment 归因；`sim_jvm` 超时不能单凭该标签判定为硬件错误。

## 正式切换前的验收

1. 完成当前实验后，在依赖齐全、与现有任务隔离的 checkout 应用补丁。不要在正在跑的工作区应用。默认路径先复测原有正确和失败样本，不调用模型重新生成候选。
2. 用固定的两个不同 overlay 和对应 ELF，分别测试默认、隔离单槽及隔离双槽。核对 sbt 实际导出格式、资源相对路径、JVM 参数、UART 输出、结果、周期、失败符号、产物哈希与原路径一致。出现串用设计或路径不兼容则禁止上线。
3. 在一个槽运行长仿真，另起硬件检查和第二个仿真，验证前者结束前后两者能推进。确认超时、兄弟验证取消后没有残留 JVM、锁或仿真目录。记录峰值内存、磁盘和总吞吐，按真实成功样本校准墙钟上限。
4. 对所有实验组统一启用或统一关闭；勿混用仿真协议对比历史数据。关闭：移除 `CFU_ISOLATED_SIM`。已将两个已验收的 CRC32 A1（R1、R3）候选复制至独立目录，以双槽执行真实 sbt / MiCoSocSim 对照；两者均 verify=1、结果 11433，分别为 1622、1107 周期，与归档一致。尚未验证其他工作负载、语言或整批吞吐收益。隔离模式强制使用私有 SPINALSIM_WORKSPACE，协议版本、槽数和超时进入 profile 缓存和验收指纹。

离线测试（仓库根目录，mico_env）：`python -B -m unittest agents.tests.test_isolated_sim agents.tests.test_sbt_guard agents.tests.test_parallel_validation agents.tests.test_process_tree_cleanup agents.tests.test_failure_observations agents.tests.test_observation_evidence agents.tests.test_module_layout`。
