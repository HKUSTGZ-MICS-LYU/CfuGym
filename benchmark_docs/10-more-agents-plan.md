# 10 · 更多 Agent 支持策划：Claude Code / Codex / DSH headless

状态：**策划稿，尚未实现**。本文只定义接入边界、各 CLI 配方、需要改动的模块和分阶段验收，不改动现有 `cfubench` 行为。当前可直接运行的实现仍是 [OpenCode × Embench pilot](pilot.md)。

本文中的 CLI 参数已在本机现有版本上核对（Claude Code `2.1.229`、Codex `0.174.0`、DSH `0.3.0-rc.1`、OpenCode `v2.5.1`）；这些版本只用于确认接口形态，正式接入必须在镜像构建和预检中锁定版本与摘要。

## 1. 背景与现状

`cfubench` 的评测协议已经与具体 agent 解耦：公开工作区、`bench check` / `bench submit`、文件收据、解封后重建和独立评分都属于 benchmark 核心。但“启动并运行一个 coding agent”的实现仍集中在 OpenCode：

| 位置 | 当前耦合 |
| --- | --- |
| [`cfubench/__main__.py`](../cfubench/__main__.py) | `--agent` 的 choices 只有 `opencode`；`--opencode-bin`、`--config`、`--plan-first` 和 OpenCode 配置生成直接写在主流程里。 |
| [`cfubench/opencode.py`](../cfubench/opencode.py) | 同时负责 bwrap/Docker 沙箱、OpenCode argv、`events.jsonl` 解析、plan/build 两阶段和 `agent.json` 发布。 |
| [`cfubench/llm_config.py`](../cfubench/llm_config.py) | `opencode_config()` 生成 OpenCode 专用 provider JSON。 |
| [`cfubench/benchmark.py`](../cfubench/benchmark.py) | 子进程参数转发是 OpenCode 专用；进度解析 `EventTail` 假定 OpenCode 事件格式。 |
| [`cfubench/repair.py`](../cfubench/repair.py) | recipe 记录和调用参数沿用 OpenCode 形态。 |
| [`containers/cfubench/Dockerfile`](../containers/cfubench/Dockerfile) | 基础镜像只装工具链和 `bench`/`selftest`/`llm-relay`；OpenCode 由宿主机只读 bind mount 到 `/opt/opencode`。 |
| [`cfubench/llm_proxy.py`](../cfubench/llm_proxy.py) | 已支持 OpenAI Chat Completions、Responses 和 Anthropic Messages 的转换，但请求认证目前只检查 `Authorization: Bearer`，未知端点直接 404。 |

因此，新增 agent 不应复制一份 `opencode.py`，也不应改动评分、收据或任务格式。正确做法是抽出“受管 agent 适配器 + 公共沙箱/运行器”，让每个 CLI 只拥有自己的启动参数、配置注入、权限模式和事件分类。

## 2. 目标与非目标

**目标**

1. 在同一个 `cfubench` 命令下支持 `opencode`、`codex`、`dsh`（headless）和 `claude-code` 四种受管 CLI，使用相同的公开任务、预算、封存、收据和评分路径。
2. 保持三种结果入口不变：正常退出收集、显式 `bench submit`、离线导入。任何 agent 都不需要提交 Git commit、固定格式的最终回答或特定工具调用序列。
3. 默认关闭外网、隔离凭据和用户主目录；模型请求只经过每 run 的本地代理，并由代理锁定模型、计量调用和 token。
4. 以 `bare` 提示词配置为默认：只给版本化任务指令和固定环境信息，不注入 `CfuDesignState`、旧 solver 提示词、隐私笔记或上一轮失败摘要。
5. 把 agent 名称、版本、二进制/镜像摘要、权限模式、配置摘要、模型和网络赛道写入 `recipe.json`，结果可追溯到具体适配器。

**非目标**

- 不把不同 agent 的内部工具、系统提示词和规划行为强行统一；这些差异本身就是要比较的系统差异，只记录不隐藏。
- 不承诺交互式桌面、订阅登录态、个人 OAuth/keychain 或厂商云端的完整复现；这些只能进入开放网络赛道或外部导入。
- 不在自动化测试中调用真实 LLM 或真实厂商 API。
- 不改动 `grading.py`、隐藏验证器、任务 ABI、CFU 功能评分规则或现有收据格式。

### 2.1 关于 agent 自带的 system prompt（口径必须说清）

**会带，而且这是 agent 系统的一部分。** Claude Code、Codex、DSH headless、OpenCode 都不是裸模型 API，而是“自带 system/developer prompt + 工具 schema + 运行时编排”的完整 agent。`bare` 的含义是**不额外注入 CfuGym 自己的 system prompt、技能、研究笔记、旧 solver 提示词或上一轮失败摘要**，不是把厂商自带的 system prompt 剥掉。因此本文的跨 agent 比较应称为 agent/system 比较，不能称为纯模型比较。

接入时需要区分三层内容：

1. **CLI 原生 system/developer prompt 与工具定义**：由 agent 自己带入，属于被比较的系统；不要试图伪装成不存在。`--bare`、`--ignore-user-config`、隔离配置目录只能关闭用户级上下文，不能移除这层。
2. **工作区/用户自动发现的上下文**：`CLAUDE.md`、`AGENTS.md`、用户 plugins、skills、memory、MCP、项目 hooks 等。受管 `bare` 运行应确保 `/work` 只有公开任务文件，并通过隔离 HOME/配置目录和 `--bare`/`--strict-mcp-config` 等开关阻断这类注入；预检用诱饵文件验证未读取。
3. **Benchmark 任务指令**：只通过 `runs.prepare()` 生成的低层任务说明和固定环境信息传入，不含额外平台提示。

若为了做“统一 system prompt”实验而使用 `--system-prompt` 等覆盖开关，那属于单独的 `custom`/研究组，必须记录覆盖后的提示词摘要、工具集和权限，不能与 `bare` 结果混排；覆盖也不会消除 CLI 内部工具编排差异。

验证方式：在离线测试中用假上游捕获实际请求，确认原生 system/developer prompt 与工具定义被完整转发（代理翻译不能静默丢失或重复），并在私有记录中保存版本、提示词长度/摘要等元数据；不要在公开结果中复制厂商提示词正文。原生提示词和工具 schema 同样计入 token 预算。

## 3. 总体设计

### 3.1 适配器边界

新增 `cfubench/adapters/`（或等价模块），把“agent CLI 差异”收敛到一个小接口；公共运行器依然负责沙箱、控制 socket、代理、超时、日志和状态分类。

建议的适配器职责：

| 职责 | 归属 |
| --- | --- |
| 二进制/镜像名、版本、默认启动命令 | 各 agent 适配器 |
| 任务调用方式、prompt 传输（stdin/main） | 各 agent 适配器 |
| 权限/沙箱/网页工具关闭配置 | 各 agent 适配器 |
| provider 配置、认证环境变量、目标协议 | 配置生成器 + 适配器声明 |
| 事件流解析、provider 错误识别、会话 ID（可选） | 各 agent 适配器 |
| 工作目录、`/work`、`/scratch`、`/home/agent`、平台只读挂载 | 公共运行器 |
| `bench` 客户端、控制 socket、LLM relay 挂载 | 公共运行器 |
| deadline、进程组终止、超时/退出码分类 | 公共运行器 |
| `agent.json`、`recipe.json`、`llm_usage.json` 发布 | 公共运行器 |
| 收据、清点、隐藏评分 | 现有 `runs.py` / `grading.py`（不改语义） |

适配器返回一个 `LaunchPlan`（argv、env、配置挂载、prompt 文件/stdin 方式、事件解析器），公共运行器执行它。这样 `benchmark.py`、`repair.py` 和日志/进度层都只面对同一种计划结构。

**兼容性要求**：现有 `cfubench.opencode` 的公开函数、常量以及测试常用的 patch 点（例如 `opencode.sandbox`、`opencode.subprocess.run`、`opencode.docker_image_digest`）必须保留；OpenCode 的启动参数和输出目录布局保持不变，避免已有收据、测试和 pilot 文档失效。

### 3.2 统一启动契约

所有受管 agent 遵循同一契约：

- 工作目录：`/work`；可写临时区：`/scratch`；独立的 `/home/agent`；平台源码只读挂载在 `/platform/repo`。
- 外部隔离：Docker 路径必须具备 `--read-only`、`--cap-drop ALL`、`no-new-privileges`、PID/内存/CPU 限制和 `--network none`（除开放网络赛道）；bwrap 路径保持现有约束，但没有资源限制，只用于本地开发或开放赛道。
- 模型访问：每 run 生成随机代理 token；配置里的上游地址只指向 `127.0.0.1:18080`（Docker 闭网时经 `/run/cfubench/llm.sock` 的 `llm-relay`）；上游 API key 永远不进入沙箱。
- 权限：agent 自身的确认提示必须关闭（外部沙箱已经是边界），但其内部 sandbox 模式要明确记录为“外层隔离、内层绕过/只读允许”。任何会阻塞等待用户输入的默认模式都必须在预检中拒绝。
- prompt：优先通过 stdin 或只读文件传递，避免超长 argv 和进程列表暴露；任务指令由 `runs.prepare()` 生成，不在适配器里改写。
- 结束：退出码 0 或显式 `bench submit`；适配器只负责识别“agent/provider 错误”，不把普通文本输出当成成功或失败证据。

### 3.3 三条接入路线

| 路线 | 适用情况 | 约束 |
| --- | --- | --- |
| **受管代理路线**（首选） | agent 支持自定义 base URL / OpenAI 或 Anthropic 兼容 provider，且能用 API key 方式启动 | 必须走 `--llm-config`（Host 持有上游 key），闭网时要求 Docker 镜像与 `llm-relay`；由代理计量 token/call 并注入预算提醒。 |
| **开放网络路线** | 需要 `--allow-network` 的本地调试，或客户端必须自行访问外网 | 记录 `network_mode: host`，按现有规则打 `open_network` taint；不能与闭网代理结果混排。 |
| **外部导入路线** | 只有订阅登录、云端会话或厂商私有接口，无法注入代理 | 只接收最终补丁/文件并使用同一离线评分；不认证 solve 时间、工具权限或在线预算（对应 [04-agents.md](04-agents.md) 的 `predictions` / `external`）。 |

本次策划的受管实现只做第一条路线。若某个 agent 只能通过第二条或第三条运行，应在 CLI 中显式拒绝为 managed，而不是偷偷挂载用户登录目录。

### 3.4 运行时与镜像策略

OpenCode 是单文件可执行程序，当前直接从宿主机只读挂载；Claude Code 和 DSH 是 Node 应用，Codex 是原生二进制，运行时依赖差异较大。建议：

1. **求解镜像与评分镜像解耦**：`--image` 继续表示基础工具链镜像，供 Zone B 评分和基线校验使用；新增 `--agent-image` 表示包含固定版本 agent CLI 的只读求解镜像。两者的 `cfubench.platform.manifest_digest` 都来自同一个平台快照，评分永远使用基础工具链镜像，保证不同 agent 的测量环境相同。
2. 新增 `python3 -m cfubench.image_build --agent codex|dsh|claude-code --tag ...`：从基础镜像派生，安装锁定的 CLI/runtime，写入 `cfubench.agent.name`、`version`、`binary_sha256` 等标签，构建时不带任何凭据、用户配置、MCP、skill 或项目文件。
3. `run` / `run-and-grade` / `benchmark` 增加 `--agent-image`；受管闭网运行要求 agent image。`run-and-grade` 用 agent image 求解、用 `--image` 评分。现有 OpenCode `--image` 绑定宿主机的行为保留兼容，但新适配器不依赖宿主机 Node 环境。
4. 开放网络/bwrap 调试仍允许 `--agent-bin` 指向宿主机可执行文件；预检记录其版本和 SHA-256，并标记为本地开发证据。Node 应用若需额外模块目录，必须把整个锁定运行时目录作为只读单元处理，不能只挂一个入口脚本。

### 3.5 代理、认证与协议补齐

[`llm_proxy.py`](../cfubench/llm_proxy.py) 已经有 `/v1/chat/completions`、`/v1/responses`、`/v1/messages` 及 usage 统计，但接入新客户端前还要做：

- **认证头**：Anthropic 客户端通常发送 `x-api-key`，Codex/OpenAI 客户端发送 `Authorization: Bearer`。代理应对两种头做常量时间比较，接受同一个 per-run token；只在对应协议路径开放，不把 `x-api-key` 当通用上游 key。
- **协议请求形状**：用真实客户端的“捕获到假上游”测试覆盖流式 SSE、工具调用/工具结果、thinking/reasoning 字段、`tool_choice`、系统提示词位置、重试和 `max_tokens` 字段差异。若客户端使用 `count_tokens` 等额外端点，先在假上游捕获流量，再决定实现最小兼容还是显式拒绝。
- **上游模式**：当 `api_mode` 与客户端协议一致（Anthropic 上游直通、OpenAI 上游直通）时优先直通；需要转换时，转换后的工具调用和流式事件必须通过测试，不能仅凭 `200` 判断兼容。
- **预算与账单**：`--max-llm-calls` / `--max-total-tokens` 仍由代理统一计数；预算提醒只用协议允许的方式注入（当前实现已对 chat/responses/anthropic 分别处理）。若客户端绕过代理直连外部 provider，则该 run 必须标记为未计量/开放网络，不能声称受 token 预算约束。
- **隐藏调用**：DSH 的 session title LLM、Claude Code 的辅助请求、Codex 的重试都可能消耗预算。默认关闭可关闭的非必要辅助调用，其他调用计入真实用量；`llm_usage.json` 要能解释额外调用来源。
- **配置摘要**：代理生成的配置文件只含本地地址、随机 token 和锁定模型；上游 key、宿主环境变量、个人配置不进入 run 目录。`recipe.json` 记录配置摘要和协议种类，不记录 token 或 key。

### 3.6 完成、封存与错误分类

- 所有适配器共用现有 `bench submit` 控制路径；适配器不得添加私有提交协议或额外文件白名单。
- 正常退出 0 后的文件收集、缺失文件/越权文件/链接/symlink 检查、`sealed` 收据和后续 `grade` 流程保持不变。
- 适配器只负责把事件流中的 provider 报错、协议解析失败、明显的非零退出归为 `agent_error` 或 `failed`；具体状态映射与现有 `opencode.py` 对齐，并在所有 agent 上做负例测试。
- 不把 agent 的最终自然语言回答作为评分输入；不解析“测试通过”“PASS”之类的文本。

## 4. 各 Agent 配方

以下是受管、闭网、代理模式的目标启动形态。所有示例中的模型、token、端口和路径都由适配器在运行时生成，不写死在仓库里；`--plan-first` 仅保留给 OpenCode（它依赖 OpenCode 的 Plan/Build agent 语义），其他 agent 暂不提供两阶段。

### 4.1 OpenCode（基线，保持兼容）

- 启动：`opencode run --standalone --format json --auto --model <locked-model>`，保持现有 `--opencode-bin`、`--config`、`--plan-first` 行为。
- 配置：继续生成 `opencode-proxy.json`，指向本地代理；`permission.webfetch/websearch` 为 `deny`。
- 事件：沿用现有 `_inspect_events` / `_web_tools_used` / `EventTail`；不要因为重构改变其解析语义。

### 4.2 Codex

**启动形态（建议）**

```bash
codex exec --json --ephemeral --skip-git-repo-check \
  -C /work \
  --dangerously-bypass-approvals-and-sandbox \
  --model <locked-model> -
```

- `-` 让 `codex exec` 从 stdin 读取任务，避免命令行长度和进程表暴露；`--json` 输出 JSONL 事件。
- 外层 Docker/bwrap 已经是隔离边界，因此在受管沙箱内使用 `--dangerously-bypass-approvals-and-sandbox`（该 flag 的帮助明确说明只用于外部已隔离环境），避免 Codex 自己的审批/沙箱与容器限制叠加导致卡住。recipe 必须记录 `permission_mode: "external-sandbox"`，禁止在无外层沙箱的宿主上使用。
- `--ephemeral` 避免会话落盘；`--skip-git-repo-check` 允许在无 `.git` 的 `/work` 中运行；不要挂载宿主 `~/.codex`。

**配置与认证**

- 每次运行生成独立的 `$CODEX_HOME/config.toml`（放在只读配置目录或每 run 的 `home`，不得指向宿主 `~/.codex`），声明自定义 `model_provider`：
  - `base_url = "http://127.0.0.1:18080/v1"`（闭网 Docker 下由 `llm-relay` 承接），
  - `env_key = "CFUBENCH_PROXY_TOKEN"`（只注入随机 per-run token），
  - `wire_api` 按代理实际支持的协议选择 `responses` 或 `chat`，并与上游 `api_mode` 通过测试配对。
- 不设置/不传入宿主 `OPENAI_API_KEY`、ChatGPT 登录文件或团队配置；`HOME` 指向隔离目录。
- 预检检查 Codex 版本、配置解析成功、没有访问宿主机认证文件的迹象。

**风险与验证**

- Codex 使用的 `/v1/responses` 路径必须覆盖工具调用、流式事件和 usage；当前代理有转换实现，但需要真实事件样本的离线测试。
- `--ignore-user-config` 会连同生成配置一起忽略；因此应使用隔离 `CODEX_HOME` 而不是依赖该 flag。若团队希望用纯 `-c key=value` 启动，也可以记录为另一种配方，但不要混用宿主配置。

### 4.3 DSH headless

**启动形态（建议）**

```bash
dsh --profile headless --json \
  --permission-mode workspace-write \
  --approval-policy never \
  -
```

- `--profile headless` 进入单任务非交互模式，`--json` 输出换行 JSON 事件；`-` 从 stdin 读取任务。
- `--approval-policy never` 关闭等待确认；权限预设先选 `workspace-write`，并在预检中确认 `/work`、`/scratch` 和 `/home/agent` 的可写性；若 DSH 的预设不允许 `/scratch`，通过 `--add-dir` 或镜像内目录布局解决，不能退回到无外层隔离的运行。
- 使用隔离的 `DSH_HOME`（例如 run 内 `/home/agent/.dsh`），禁止读取宿主 `$HOME/.dsh`、凭证、会话和插件。

**配置与认证**

- 在隔离 `DSH_HOME` 中准备/初始化 headless profile，并写入生成的 `cordis.patch.yml`。已有 `llm-pi-ai` 自定义 provider 配置支持三种协议，可按代理选择：
  - `api: openai-completions` 或 `openai-responses`（按上游/代理模式），
  - `baseURL: http://127.0.0.1:18080/v1`，
  - `apiKeyEnv: CFUBENCH_PROXY_TOKEN`，
  - 显式 `models: [{id: <locked-model>}]`。
- 通过 `agent-default-model` 固定 `provider` 和 `model`，避免自动发现、默认官方 provider 或账户登录路径。headless 模板已关闭部分账户/授权插件，但仍需确认 `deepseek-auth`、凭证存储和会话持久化不会读取宿主目录。
- **关闭 `session-title-llm`**：headless 模板包含会话标题生成插件，它会额外调用 LLM，既消耗代理预算又改变 `bare` 行为；至少要在配置中禁用或将其计入预算并在记录中标注。不要让它静默产生第二条模型流量。
- `llm-retry`、重试策略和其他可能隐藏调用要显式测试；所有模型流量必须命中代理。

**风险与验证**

- DSH 是 Node 应用，必须放入锁定版本的 agent 镜像或完整只读运行时，不要假设宿主 `node_modules` 可被单文件挂载。
- 需要捕获真实 headless JSON 事件，覆盖 provider 错误、工具调用、权限拒绝、会话 ID 和最终结果字段；错误事件即使退出码为 0 也要能识别。
- 预检验证离线启动不会尝试安装插件/下载资源；任何联网初始化都必须移入镜像构建。

### 4.4 Claude Code

**启动形态（建议）**

```bash
claude -p --bare \
  --output-format stream-json --verbose \
  --permission-mode bypassPermissions \
  --no-session-persistence \
  --strict-mcp-config \
  --settings /config/claude-settings.json \
  --model <locked-model>
```

任务文本通过 stdin 传入（不放在 argv）。`--bare` 是关键隔离开关：跳过 hooks、LSP、plugin sync、auto-memory、后台预取和 keychain 读取，认证严格走 API key/apiKeyHelper；不要挂载 `~/.claude` 或任何 OAuth 登录目录。

- `--permission-mode bypassPermissions`（必要时按锁定版本同时加 `--dangerously-skip-permissions`）只允许在受管外部沙箱内使用；`--no-session-persistence` 禁止会话落盘；`--strict-mcp-config` 在无 `--mcp-config` 时阻断用户 MCP。
- `--settings` 指向镜像/运行生成的只读 JSON，仅放权限与模型相关的最小设置；不包含宿主凭据。`--bare` 仍需按版本确认哪些系统设置会被加载，预检必须覆盖“无交互提示、无用户级插件、无宿主配置读取”。
- 通过 `--disallowedTools` 或设置禁用 `WebSearch`/`WebFetch`（闭网本身也阻断，二者都要验证）；若使用开放网络赛道，记录 web 工具使用并打 taint。

**配置与认证**

- 环境变量指向代理：`ANTHROPIC_BASE_URL=http://127.0.0.1:18080`；token 通过 `ANTHROPIC_AUTH_TOKEN` 或 `ANTHROPIC_API_KEY` 注入随机 per-run 值（按锁定版本的认证逻辑实测选择，不能两者同时泄漏宿主值）。`HOME` 使用隔离目录。
- 代理需要接受 Anthropic 客户端的认证头（优先补齐 `x-api-key`），并验证 `/v1/messages` 的流式事件、tool_use/tool_result、thinking 块和 usage。若 Claude Code 请求 `/v1/messages/count_tokens` 等额外端点，基于假上游捕获结果实现最小兼容。
- 当上游就是 Anthropic Messages 时可直通；当上游是 OpenAI Chat/Responses 时使用现有翻译层，但必须通过协议测试后才能声明受管支持。

**风险与验证**

- 这是三者中协议和认证差异最大的适配器：首要工作不是命令行，而是证明 Anthropic 请求在代理转换下完整可用，且不会退回到宿主登录态。
- 预检检查 `--bare` 下没有读取 keychain/OAuth、没有后台更新、没有等待审批；若某个版本无法稳定关闭这些行为，则将该组合降级为开放网络或外部导入，而不是放宽沙箱。

## 5. 需要修改的模块与接口

| 模块/文件 | 建议改动 |
| --- | --- |
| `cfubench/adapters/`（新增） | 适配器协议、agent 注册表、各 CLI 的 argv/配置/事件分类；OpenCode 适配器可通过薄封装复用现有 `opencode.py`。 |
| `cfubench/opencode.py` | 第一轮尽量不改；仅把可复用沙箱/进程辅助逻辑提出来时保留所有公开名称和测试 patch 点。 |
| `cfubench/__main__.py` | `--agent` choices 来自注册表；新增 `--agent-image`、`--agent-bin` 及每 agent 的兼容别名；把 OpenCode 专用配置生成移入 adapter；保留 `--opencode-bin`、`--config`、`--plan-first` 兼容。 |
| `cfubench/llm_config.py` | 增加按 agent 生成配置的函数（OpenCode JSON、Codex TOML、DSH patch YAML、Claude settings JSON），统一只含本地 token，不写上游 key；保留 `opencode_config()` 签名。 |
| `cfubench/llm_proxy.py` | 支持 `x-api-key` 认证；补齐实测需要的端点/协议字段；确保所有 agent 预算、usage、流式用量一致。 |
| `cfubench/benchmark.py` | 转发新参数和 agent image；把进度事件解析改为 adapter 提供或优雅降级为阶段进度；summary 增加 agent 版本/摘要字段但保留旧字段。 |
| `cfubench/repair.py` | 只需跟随统一 recipe/参数转发；默认单次提交协议和预算规则不变。 |
| `cfubench/runs.py` / `storage.py` | 清理逻辑识别新配置文件；网络/track/taint 逻辑沿用；recipe 扩展字段不得改变收据摘要算法。 |
| `cfubench/image_build.py`、`containers/cfubench/` | 增加 agent 镜像构建与标签校验；基础评分镜像保持不含 agent 私有内容。 |
| `benchmark_docs/04-agents.md`、`pilot.md`、`README.md` | 增加各 agent 命令示例、依赖和“已实现/仅策划”状态；不要在实现前把策划命令写成可运行命令。 |

**CLI 兼容性细节**

- 现有 `--opencode-bin`、`--config`、`--plan-first` 继续有效；`--config` 仍按 OpenCode 配置解释，新 agent 使用自动生成的代理配置（或显式 `--agent-config`）。跨 agent 组合在参数校验阶段报错，不能静默忽略。
- `--model` 在 `--llm-config` 模式下仍由代理锁定上游模型；直接使用 `--model` 时，各适配器负责把它映射到自身 CLI 参数。recipe 同时记录 `requested_model`、`locked_model` 和 `protocol`，避免把不同命名空间混为一谈。
- `--plan-first` 仅 OpenCode 支持；其他 agent 传入时直接报错。未来若需要通用两阶段，再单独设计，不要假装 Claude Code/Codex/DSH 有 OpenCode 的 Plan/Build 会话语义。

## 6. 分阶段实施与验收门槛

| 阶段 | 范围 | 退出条件 |
| --- | --- | --- |
| **P0 · 适配器边界** | 注册表、公共启动契约、配置生成接口、公共事件分类；OpenCode 全部行为不变。 | 现有 `agents.tests.test_benchmark_*` 全部通过；`--agent opencode` 生成文件逐字段兼容；新增注册表/锁定配置单测；不引入新依赖。 |
| **P1 · Codex** | 隔离 `CODEX_HOME` + 自定义 provider + `codex exec` 假 CLI 测试；agent 镜像构建。 | 假 CLI 断言 argv/stdin/env/挂载/无宿主配置；provider 错误与超时分类正确；`run-and-grade` 用 agent image 求解、基础镜像评分；一次人工小预算 live smoke。 |
| **P2 · DSH headless** | 隔离 `DSH_HOME`、headless profile、`cordis.patch.yml`、禁用/计量 title LLM、事件解析。 | 离线预检证明不读宿主 `$DSH_HOME`、不联网初始化；`--approval-policy never` 下无挂起；假 CLI 覆盖提交/退出/错误；一次人工 live smoke。 |
| **P3 · Claude Code** | `--bare` 隔离、Anthropic 代理认证/协议补齐、settings 与工具禁用。 | `x-api-key` 和 `Bearer` 认证测试；Messages 流式/工具/usage 转换测试；假 CLI 不读取宿主凭据且不等待审批；一次人工 live smoke。 |
| **P4 · 批量与报告** | `benchmark.py`/`repair.py` 参数与进度、summary/recipe 字段、文档与 leaderboard 标注。 | 同一任务用 OpenCode/Codex/DSH/Claude Code 的假 CLI 产生相同封存摘要并由同一 grader 给出相同裁决；mini 基线校验通过；不混排不同网络赛道、预算或权限模式的结果。 |

建议顺序：**P0 → Codex → DSH → Claude Code → P4**。Codex 最接近现有 OpenAI 兼容代理且是单二进制；DSH 需要处理 profile/辅助调用；Claude Code 需要最多的 Anthropic 协议与认证验证。每个阶段独立可合并，除 P0 外不阻塞其他适配器的集成测试。

## 7. 测试计划

自动化测试全部使用本地假 CLI、假上游和固定文件，不调用真实 LLM：

| 类别 | 必测内容 |
| --- | --- |
| 适配器契约 | 每个 agent 的 argv、stdin prompt、配置路径、版本检查、权限 flag、事件解析和退出分类；`--agent` 非法组合报错。 |
| 隔离 | 宿主 `~/.codex`、`~/.claude`、`$DSH_HOME`、API key 和 personal config 不被挂载/读取；沙箱内只有随机 token；配置和日志不含上游 secret；工作区外写入被拒。 |
| 代理协议 | 每个客户端协议至少覆盖非流式、流式、工具调用、错误响应、usage 统计、401/429 和预算提醒；验证上游模型锁定及 token 预算不会被绕过。 |
| 封存与评分一致性 | 假 agent 修改允许文件并退出 => 可封存；不修改 => `invalid`；额外路径/链接/只读文件修改 => `invalid`；非零退出 => 明确失败；超时 => `timeout`；假 agent 调用 `bench submit` 后继续写文件不能替换收据。 |
| 回归 | 现有 `test_benchmark_pilot`、`test_benchmark_llm`、`test_benchmark_runner`、`test_benchmark_network`、`test_baseline`、`test_repair_track` 全部通过；不新增联网测试。 |
| 人工 live smoke | 每个 agent 启动前记录版本/镜像摘要、只跑一个短任务、显式设置 timeout/call/token 预算、不并行、不进入离线测试套件；结果仅作为接入验证，不直接写入 leaderboard。 |

## 8. 记录、公平性与风险

- **可比性**：不同 CLI 是不同的 agent 系统，不是同一模型的纯模型比较。报告应同时展示 agent、CLI 版本、模型、代理协议、权限模式、网络赛道和预算；只在相同条件下比较。OpenCode 的 `plan_first` 与其他 agent 结果不混排。
- **信任等级**：保留现有 `VERIFIED`/taint 语义；开放网络路线继续打 `open_network`；任何由适配器检测到的网页工具使用打 `web_tool_used`。代理闭网路线记录 `network_mode: proxy_only`，不等于隐藏评分已验证。
- **主要风险与缓解**：
  1. **登录态泄漏**：客户端可能默认读取 OAuth/keychain 或用户插件；用 `--bare`/隔离 HOME/隔离配置目录强制关闭，并在测试中放置诱饵文件验证未被读取。
  2. **协议转换不完整**：工具调用、thinking、流式和错误事件可能被现有简版转换遗漏；先用假上游捕获真实请求形状并补测试，不能只看 HTTP 200。
  3. **隐藏模型调用**：标题生成、重试、自动补全等可能绕过预算；禁用非必要调用、所有 provider 必须指向代理、记录 `llm_usage.json` 真实用量。
  4. **嵌套沙箱/审批阻塞**：各 CLI 自带审批与沙箱可能与外层容器冲突；外层受管运行统一关闭内层审批并记录，预检必须覆盖“无交互提示”。
  5. **镜像膨胀与确定性**：Node/CLI 版本漂移会改变结果；agent 镜像锁定版本和哈希，评分镜像与求解镜像分离，构建后校验平台标签与可执行版本。
  6. **路径/清理差异**：新客户端可能在 HOME 或 `/tmp` 写会话缓存；每 run 使用独立 home/scratch 并在结束时清理，禁止读取上一 run 状态。

## 9. 待决策项

1. **受管运行的镜像交付方式**：优先采用“基础评分镜像 + 独立 agent 求解镜像”；是否同时保留 OpenCode 现有的宿主机 bind mount 作为兼容路径，需在 P0 中确认。默认建议保留兼容但文档标注为旧路径，新 agent 只走 agent image。
2. **Claude Code 的认证配置**：按锁定版本实测选择 `ANTHROPIC_AUTH_TOKEN` 还是 `ANTHROPIC_API_KEY` 与代理对接；若某个版本必须依赖宿主登录态，则只允许开放网络或外部导入，不纳入闭网受管结果。
3. **DSH 的权限/额外目录**：确认 `workspace-write` 在 Docker 只读根文件系统下对 `/work`、`/scratch`、`/home/agent` 的可用性；若必须添加目录，写入生成配置并在 recipe 中固定记录。
4. **leaderboard 展示字段**：是否需要新增 `Agent` 列和版本/摘要筛选；在 P4 与现有 `Provider` 字段一起设计，避免把旧结果误标为新协议结果。
