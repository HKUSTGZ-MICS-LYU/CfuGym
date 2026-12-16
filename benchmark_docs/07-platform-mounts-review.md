# 07 · Platform Mounts (P1 & P2) 实施审核意见

- **审核对象**：`benchmark_docs/07-platform-mounts.md` 及对应 P1/P2 实施提交（`46bfb34d`..`9a0613d6`）
- **审核方式**：静态代码与文档核对（当前沙箱环境未安装 `conda`/`mico_env` 及 `langgraph`，未执行 `agents.tests.*` 离线单测）
- **总体结论**：P1（白名单快照 + 只读 `/platform/repo`）与 P2（Amaranth 发射器迁移 + 无 Vivado 不可变 Docker 镜像 + 离线公共 `selftest` + 按不可变 `image_id` 启动）整体架构清晰、边界意识强；但仍存在 **4 项高优先级（竞态/安全/一致性）** 和 **3 项中优先级（功能边界/Dockerfile/文档对齐）** 问题，建议在进入 P3 前先补齐。

---

## 一、高优先级问题（安全边界 / 竞态 / 正确性）

### 1. `docker_image_digest()` 与 `image_build.py` 存在 tag TOCTOU 竞态
- **位置**：
  - `cfubench/opencode.py` L56–L75（`docker_image_digest`）
  - `cfubench/image_build.py` L49–L68（`build_image`）
- **问题**：
  - 提交 `9a0613d6` 已改为按解析出的不可变 `image_id` 启动容器，但 `docker_image_digest()` 自身对可变 `image` tag 连续发起了**两次独立的 `docker image inspect`**（第一次取 `{{.Id}}`，第二次再对同一个可变 `image` tag 取 `cfubench.platform.manifest_digest` 标签）。若 tag 在两次 inspect 之间被重指，校验的 label 与返回的 `identity` 不是同一个镜像。
  - `image_build.build_image()` 同样在 `docker build` 后对可变 `tag` 做了两次 `inspect`，且未传 `--iidfile`。
- **修复建议**：
  - `docker_image_digest()` 改为单次 `docker image inspect --format '{{json .}}' <image>`，从同一次 JSON 响应中原子读取 `Id` 与 `Config.Labels["cfubench.platform.manifest_digest"]`。
  - `build_image()` 给 `docker build` 增加 `--iidfile <tmpfile>` 捕获构建产物 ID，再对该不可变 ID 做单次 `inspect` 校验 label。

### 2. `platform_snapshot.py` 存在祖先路径 symlink 漏检与无关子模块污染 digest
- **位置**：
  - `cfubench/platform_snapshot.py` L56–L76（`_digest_payload`、`_git_metadata`）
  - `cfubench/platform_snapshot.py` L79–L125（`_walk`、`_collect`）
  - `cfubench/platform_snapshot.py` L154–L210（`_load`、`ensure_snapshot`）
- **问题**：
  1. **祖先目录 symlink 漏检**：对多级 allowlist 路径（如 `benchmarks/embench-iot/support/beebsc.c`、`ext/rvls/bindings/jni`），`_walk()` 仅对末级路径调用 `os.lstat(root / rel)`，未逐级检查中间父目录。如果中间目录是指向仓库外部的符号链接，`os.lstat` 会沿途跟随而不会报错。
  2. **无关子模块污染 `manifest_digest`**：`_git_metadata()` 收集了全部 `git submodule status --recursive`（包含**不在白名单内**的 `benchmarks/PolyBenchC`、`ext/NaxSoftware`、`ext/riscv-isa-sim` 等），且 `_digest_payload()` 仅排除了 `source_commit` 而保留了全部 `gitlinks`。一旦无关子模块变更，即使 `/platform/repo` 内容完全没变，digest 也会改变，导致已构建的 P2 镜像被误拒。
  3. **缓存快照未设只读且命中时未校内容**：缓存目录 `agents/generated/platform/<digest>/repo` 构建后未 `chmod -R a-w`，宿主机若误改其中文件，`_load()` 只校验 `manifest.json` 无法发现。
  4. **冗余逻辑**：`_collect()` L114–L118 先调用 `_walk(root, rel, 'file', [])` 丢弃结果，随后又对同一路径重复 `os.lstat`。
- **修复建议**：
  - 新增逐级父目录检查（从 `root` 到 `rel` 的每一段均 `lstat` 确认非 symlink 且 `resolve()` 位于 `root` 内）。
  - `gitlinks` 仅保留白名单涉及的子模块，或直接从 `_digest_payload()` 中移除（`files` 已逐文件记录 SHA-256 锁定内容）。
  - 清理 `_collect()` 重复检查；在 `os.rename(temp, target)` 前将 `dest` 设为只读（`chmod -R a-w`，测试清理时再恢复写权限或由调用方处理）。

### 3. `grade` 未校验平台 manifest 漂移，且 `prepare` 未记录平台指纹
- **位置**：
  - `cfubench/runs.py` L117–L123（`_load`）
  - `cfubench/grading.py` L156–L165（`grade`）
  - `cfubench/__main__.py` L178–L195（`dispatch`）
- **问题**：
  - `runs._load()` 把 `record.get('platform')` 原样传回 `task_record()`，`grading.grade()` 也只是把 `task.json` 里的 `platform` 抄进报告，并未比对当前 checkout 的平台快照 digest。这与 `benchmark_docs/07-platform-mounts.md` 中“manifest 不一致时默认拒绝 `grade` 重放”的要求不符。
  - `prepare` 命令未写入 `platform.manifest_digest`，手工 `prepare -> submit -> grade` 路径缺失平台绑定。
- **修复建议**：
  - 在 `grading.grade(..., execute=True)` 时，若 `task.json` 包含 `platform.manifest_digest`，计算当前 `platform_snapshot.ensure_snapshot().digest` 并比对；不一致则拒绝重放（可按需提供显式 `--allow-platform-drift` 开关用于本地调试）。
  - `prepare` 路径也记录 `platform.manifest_digest`（可选：同时在离线单测中补覆盖）。

### 4. 调用 `docker` CLI 时剥离了宿主机环境变量，且非超时异常可能残留容器
- **位置**：
  - `cfubench/opencode.py` L64、L69、L146、L158
- **问题**：
  - `docker image inspect`、`docker run`、`docker rm -f` 均传入 `env={'LANG': 'C.UTF-8'}`。对 `bwrap` 剥离宿主环境是必须的，但 `docker` 客户端**不会**把宿主 env 透传进容器（除非显式 `--env`）；剥离 `DOCKER_HOST`、`DOCKER_CONTEXT`、`XDG_RUNTIME_DIR`、`DOCKER_CONFIG`、`HOME` 会直接导致 rootless Docker 或自定义 Docker socket 失败。
  - `solve()` 仅在 `except subprocess.TimeoutExpired` 分支执行 `docker rm -f <container_name>`；若宿主机收到 `KeyboardInterrupt` 或 `SIGTERM`，容器可能残留。
- **修复建议**：
  - 区分 `bwrap` 与 `docker` 的子进程环境：`bwrap` 继续使用最小 `{'LANG': 'C.UTF-8'}`，`docker` CLI 保留宿主机 Docker 客户端必要变量（`PATH`、`HOME`、`DOCKER_HOST`、`DOCKER_CONTEXT`、`DOCKER_CONFIG`、`DOCKER_TLS_VERIFY`、`DOCKER_CERT_PATH`、`XDG_RUNTIME_DIR`、`LANG`）。
  - 将 `docker rm -f` 兜底清理放进 `finally`（当 `container_name` 存在且未正常拿到 `returncode` 时执行）。

---

## 二、中优先级问题（功能边界 / Dockerfile / 文档一致性）

### 5. `selftest` 的功能边界与迭代性能问题
- **位置**：
  - `cfubench/client/selftest` L27、L122–L139、L162–L178、L204–L268
  - `cfubench/__main__.py` L186–L190
- **问题**：
  1. **未复制 `/work/support/`**：`_stage()` 仅从 `/platform/repo` 复制 `beebsc.{c,h}` 和 `support.h`，漏掉了任务自带的 `/work/support/*`（如 `huffbench` 的 `support/huffbench.h`，见 `cfubench/embench.py` L60）。
  2. **未透传 `--frequency-mhz`**：`__main__.py` 给 agent 的提示命令为 `selftest --task {task.name} --hw-lang {task.hw_lang}`，当任务设置了非默认 `--target-frequency-mhz` 时会静默按 100 MHz 自测。
  3. **`_public_source()` 替换规则过宽**：只搜索子串 `"body hidden from agent"` 并向前后找 `{`/`}`；若用户注释中出现相同短语会误替换别的函数体。应精确匹配完整 marker `/* verify_benchmark body hidden from agent */`（并确认属于 `verify_benchmark` 函数体）。
  4. **单次运行开销较大（优化项）**：
     - 镜像预热后删除了 `/tmp/prewarm` 且仍按 `SPINALHDL_FROM_SOURCE=1` 运行，每个新容器首次 `selftest` 都要从源码重编整套 `ext/SpinalHDL`；若构建期 `publishLocal` 到只读 Ivy 仓库并改用 `SPINALHDL_FROM_SOURCE=0`（与 07 文档推荐一致），冷启动速度会显著提升。
     - 每次 `selftest` 都 `rmtree(run_root)` 连带删除 `workspace/soc/simWorkspace/`，并串联启两次独立 `sbt`（`MiCoSocGen` + `MiCoSocSim`），仅改 C 代码时也要重建 Verilator 仿真器。
  5. **过渡期 libc 漂移风险**：`selftest` L213–L214 在 Ubuntu 24.04 镜像中自动添加 `--specs=picolibc.specs`，而当前宿主机 `grade --trusted-local` 通常使用 newlib 且不传该参数。在 P3 落地同镜像 Zone B 评测前，应在 `benchmark_docs/pilot.md` 显式标注这一过渡期差异（尤其是含 `printf`/浮点/数学库的 workload）。

### 6. Dockerfile 加固项
- **位置**：
  - `containers/cfubench/Dockerfile` L12–L82
  - `cfubench/client/entrypoint` L1–L19
- **问题**：
  1. 下载 `sbt-1.10.0.tgz`（L29–L30）未校验 SHA-256；部分 apt 包（`openjdk-21-jdk-headless`、`make`、`g++`、`python3`、`python3-yaml` 等）未锁版本。
  2. 未设置 `TMPDIR=/scratch/tmp` 且 `entrypoint` 未创建 `/scratch/tmp`，与 `07-platform-mounts.md` 的布局说明不一致；大 SoC/Verilator 编译落入 1 GiB `--tmpfs /tmp` 时有爆容量风险。
  3. `/opt/toolchains/bin` 包装清单（L37–L51）漏了 `riscv64-unknown-elf-objdump`（`sw/Makefile` L82 的 `compile` 目标依赖它，当前依赖 `PATH` 回退到 `/usr/bin` 才通过）。
  4. 镜像未设默认非 root `USER`（依赖 `docker_sandbox` 传 `--user`）。

### 7. 文档与代码的小处不一致
- **位置**：
  - `cfubench/platform_snapshot.py` L155、L201
  - `benchmark_docs/07-platform-mounts.md` L16–L28、L54
  - `benchmark_docs/pilot.md` L57
- **问题**：
  - 代码中生成的清单文件名为 `manifest.json`（且未打入镜像内部，镜像仅写入 label），而 `07-platform-mounts.md` 与 `pilot.md` 均称其为 `platform.manifest.json` 并描述其包含 license 和 tool versions。
  - `07-platform-mounts.md` 第 16–28 行的 `## Current boundary` 仍沿用实施前口吻，与顶部新增的 `Implementation status` 略有割裂，建议改为历史背景（如 `## Original pilot boundary`）。

---

## 三、建议修复清单

- [ ] **H1**：`docker_image_digest()` 单次 `inspect --format '{{json .}}'`；`image_build.py` 使用 `--iidfile` + 单次 `inspect`
- [ ] **H2**：`platform_snapshot.py` 逐级父目录 symlink 校验 + 过滤无关 `gitlinks` + 清理 `_collect()` 冗余 + 只读保护缓存快照
- [ ] **H3**：`grading.grade()` 校验 `platform.manifest_digest` 漂移（可选 `--allow-platform-drift`）；`prepare` 记录平台 digest
- [ ] **H4**：`opencode.py` 保留 `docker` CLI 必要环境变量；`docker rm -f` 清理移入 `finally`
- [ ] **M5**：`selftest` 复制 `/work/support/`、严格匹配 marker、`__main__.py` 透传 `--frequency-mhz`；在 `pilot.md` 标注 `picolibc` 过渡期差异（后续优化 SpinalHDL 预编译与 `simWorkspace` 复用）
- [ ] **M6**：`Dockerfile` 增加 `sbt` SHA-256 校验、设置 `TMPDIR=/scratch/tmp`、`entrypoint` 创建 `/scratch/tmp`、补齐 `riscv64-unknown-elf-objdump` 包装器
- [ ] **M7**：对齐 `manifest.json` / `platform.manifest.json` 命名与 `07-platform-mounts.md` 的 `Current boundary` 表述
