# Bilibili 直播流独立语音识别子进程设计

- 状态：待用户审阅
- 日期：2026-08-02
- 适用仓库：`Live_robot`
- 目标版本：第一阶段（仅网页实时字幕）

## 1. 文档用途

本文是后续编码工作的唯一功能设计基线。执行修改的人员或代理必须先阅读本文，再检查仓库中的 `AGENTS.md`（若后续新增）和当前工作树状态。

本文遵循适合 coding-agent harness 的任务表达方式：明确目标、上下文、约束、完成条件、逐文件边界、验证命令和人工验收步骤。它不是授权立即发布、提交用户隐私数据或重构无关代码。

## 2. 背景与现状

当前项目包含两套入口：

- `web_bot/app.py`：FastAPI Web 控制台，负责配置、机器人启动/停止、状态查询和 WebSocket 日志广播。
- `web_bot/bot.py`：弹幕接收、AI 回复和发送弹幕的核心逻辑。
- `web_bot/templates/index.html`、`web_bot/static/js/app.js`、`web_bot/static/css/style.css`：单页 Web 控制台。
- `live_robot_gui.py` 与 `Live_robot_deepseek_v4_pro_room_memory_py38.py`：现有桌面/独立脚本入口，首期语音功能不接入这两个入口。

现有弹幕机器人由两个 `asyncio` 后台任务组成，共享 `app.state.bot_*` 状态和 `/ws/monitor`。语音识别不得复用这些运行标志或把推理放入 FastAPI 事件循环。

仓库当前没有依赖清单、自动化测试目录或项目级 `AGENTS.md`。工作树中还存在用户自己的未提交配置和聊天记录改动；实现时必须保留它们。

## 3. 目标

用户在 Web 控制台输入或加载直播间号后，可以独立启动“语音监听”。系统在后端直接获取 Bilibili 直播流，提取音频，并通过本地 NVIDIA GPU 将直播中的全部可识别人声转成中文文字，实时显示在独立字幕页。

首期目标：

1. 语音监听和现有弹幕机器人拥有独立的启动、停止、状态和 WebSocket 通道。
2. 两项功能可以单独运行，也可以同时运行。
3. 正常直播场景下，字幕端到端延迟目标为 5～8 秒，允许偶发达到 10 秒。
4. 使用 RTX 4070 Laptop GPU（8 GB）执行本地推理，不调用云端语音识别 API。
5. 第一阶段转写所有可识别人声，不区分主播、嘉宾、游戏语音或其他说话者。
6. 字幕只保存在当前浏览器页面内存和有限后端缓冲中，不写入磁盘。
7. 直播 CDN 地址失效或网络短暂中断时，自动重新解析播放地址并恢复。

## 4. 非目标

首期明确不做：

- 不把字幕加入 DeepSeek 提示词，不触发机器人发弹幕。
- 不做说话人分离、主播身份识别、声纹识别或降噪训练。
- 不生成字幕文件、聊天记忆、数据库记录或录像。
- 不翻译、不总结、不纠错润色直播内容。
- 不捕获浏览器标签页、系统声卡或麦克风音频。
- 不修改 `live_robot_gui.py` 和独立 Python 3.8 机器人脚本。
- 不支持多个直播间同时转写；一个 Web 服务实例最多运行一个 ASR 会话。
- 不保证绕过地区限制、付费、加密、DRM 或账户权限。

## 5. 关键决策

### 5.1 进程隔离

采用“FastAPI 主进程 + Python ASR 工作子进程 + FFmpeg 解码子进程”。

```text
浏览器
  |  HTTP start/stop/status + WebSocket events
  v
FastAPI 主进程 + 进程树控制器
  |  stdin/stdout NDJSON（控制与事件）
  v
ASR Python 子进程
  |  临时 CDN URL + stdout PCM
  v
FFmpeg 子进程 ---> 16 kHz / mono / signed 16-bit PCM
  |
  v
faster-whisper (CUDA) ---> 去重 ---> transcript 事件
```

选择该结构的原因：

- GPU 模型加载、FFmpeg 阻塞读取和推理不会阻塞 FastAPI 事件循环。
- ASR 崩溃不会结束弹幕机器人；弹幕机器人停止也不会停止 ASR。
- Windows 下可以对工作进程及其 FFmpeg 子进程做明确的生命周期管理。
- 后续整合只需订阅结构化 `transcript` 事件，不需要改写音频管线。

### 5.2 运行环境

实现阶段应创建并验证一个新的 Python 3.11 项目环境，用同一个解释器启动 FastAPI 主进程和 ASR 工作子进程。不要继续以 Python 3.8 作为新 Web/ASR 环境基线。

理由：当前 `faster-whisper` 要求 Python 3.9 或更高版本；统一环境比在一个项目中硬编码两个解释器路径更容易复现。现有 Python 3.8 脚本保留，但不作为本功能验收入口。

建议的首期依赖方向：

- Python 3.11
- `faster-whisper`
- CTranslate2 对应的 CUDA 12、cuBLAS 和 cuDNN 运行库
- FFmpeg 可执行文件
- 项目已有的 FastAPI、Uvicorn、Requests、WebSockets、OpenAI SDK、Jinja2 等依赖
- `pytest`、`pytest-asyncio`、`httpx`（测试环境）

实现时必须新增以 `environment.yml` 为唯一安装基线的 Conda 环境定义，并在实际机器上验证版本组合后再固定版本；不得在未运行 GPU 自检的情况下猜测 CUDA/CTranslate2 版本。文档或脚本不得另外维护一份内容重复、容易漂移的 pip 依赖清单。

参考资料：

- faster-whisper 官方要求、CUDA 说明、模型加载与 VAD：<https://github.com/SYSTRAN/faster-whisper>
- FFmpeg 网络流重连选项：<https://ffmpeg.org/ffmpeg-protocols.html>

### 5.3 模型和推理默认值

首期默认值：

| 配置 | 默认值 | 说明 |
| --- | --- | --- |
| 模型 | `turbo` | 中文、多语言、速度和准确率折中 |
| 设备 | `cuda` | 必须使用 NVIDIA GPU |
| 计算类型 | `float16` | 4070 8 GB 的首选；显存异常时才评估 `int8_float16` |
| 语言 | `zh` | 跳过每块语言检测，降低延迟和抖动 |
| 音频采样率 | `16000` | Whisper 标准输入 |
| 声道 | `1` | 单声道 |
| 窗口长度 | `4.0 s` | 延迟与上下文折中 |
| 窗口重叠 | `0.8 s` | 减少切块边界丢字 |
| beam size | `1` | 优先实时性 |
| VAD | 开启 | 过滤无语音片段 |
| previous text conditioning | 关闭 | 降低重复循环和跨块漂移风险 |

首轮实现不要提供大量可调 UI。模型名、窗口长度等先作为后端集中常量或类型化设置存在；确认稳定后再暴露高级设置。

## 6. 模块边界

新增包：`web_bot/asr/`

### 6.1 `web_bot/asr/protocol.py`

职责：定义主进程和工作进程之间的 NDJSON 协议。

- 只依赖 Python 标准库，可在无 CUDA、无模型环境下测试。
- 负责消息创建、字段校验、JSON 编解码和协议版本检查。
- 任何一行 stdout 只能包含一个 JSON 对象；工作进程普通日志只能写 stderr。
- 未知事件必须被主进程忽略并记录脱敏警告，不能导致 Web 服务崩溃。

协议版本：`1`。

主进程发送到 worker stdin：

```json
{"version":1,"type":"start","data":{"room_id":123456,"cookie":"<pipe-only>"}}
{"version":1,"type":"stop","data":{"reason":"user_requested"}}
```

worker stdout 事件：

```json
{"version":1,"type":"status","data":{"state":"loading_model","message":"正在加载语音模型"}}
{"version":1,"type":"transcript","data":{"id":"session-seq","room_id":123456,"start_ms":4000,"end_ms":7600,"text":"识别文本","created_at":"ISO-8601"}}
{"version":1,"type":"error","data":{"code":"stream_disconnected","message":"直播流中断，正在重连","retryable":true}}
{"version":1,"type":"stopped","data":{"reason":"user_requested"}}
```

Cookie 只能经匿名管道传入，不得出现在命令行参数、stdout、stderr、异常文本或测试快照中。

### 6.2 `web_bot/asr/stream_resolver.py`

职责：将输入直播间号解析为真实房间号、开播状态和当前可用播放地址。

- 使用独立 `requests.Session`，沿用项目已有 UA；Cookie 是可选输入。
- 先解析真实房间号，再查询直播状态和播放信息。
- 从 Bilibili 返回的 `stream -> format -> codec -> url_info` 结构构建候选 URL。
- 首选 FFmpeg 易于稳定解复用的 HTTP-FLV；不可用时回退到 HLS/fMP4。
- 只把 URL 保存在内存，永不写入配置、日志、异常消息或 WebSocket。
- CDN URL 每次重连都重新解析，不缓存跨会话使用。
- Bilibili 播放接口是网站内部接口，不视为稳定公共 API。所有字段访问必须集中在此模块并带结构校验，便于接口变化时单点修复。

返回值必须是类型明确的结果，例如：

```text
ResolvedStream(
  input_room_id,
  real_room_id,
  live_status,
  stream_url,
  protocol,
  format,
  codec
)
```

### 6.3 `web_bot/asr/transcript.py`

职责：音频切块时间线、字幕规范化与跨块去重。

- 接收每个 4 秒窗口的 Whisper segments。
- 清理首尾空白但不改写主播原意。
- 使用上一条已发送文本的有限后缀和当前文本前缀做最长重合消除。
- 完全相同或规范化后为空的文本不发送。
- 只保留小型会话内状态；停止后清空。
- 不能将去重与模型推理耦合，必须可以纯单元测试。

### 6.4 `web_bot/asr/worker.py`

职责：工作子进程入口和完整 ASR 管线。

启动顺序：

1. 从 stdin 读取并校验 `start` 消息。
2. 创建停止事件和 stdin 控制读取线程。
3. 加载 `WhisperModel("turbo", device="cuda", compute_type="float16")`。
4. 解析直播间和临时播放地址。
5. 启动 FFmpeg，仅输出 `16 kHz / mono / s16le` PCM 到 stdout 管道。
6. PCM 读取器生成 4 秒窗口，保留 0.8 秒重叠，并放入容量为 2 的有界队列。
7. 推理循环取最新窗口执行识别；落后时丢弃最旧的未处理窗口，优先保持“实时”而不是累积延迟。
8. 通过 `transcript.py` 去重后，将事件写入 worker stdout。
9. 停止或异常时先结束 FFmpeg，再释放模型引用并退出工作进程。

FFmpeg 参数要求：

- 禁止视频输出：`-vn`
- 输出 PCM：`-f s16le -acodec pcm_s16le -ar 16000 -ac 1 pipe:1`
- 开启网络错误、HTTP 错误和 streamed 输入重连能力。
- 设置有限的读取超时和最大单次重连延迟。
- 使用 `create_subprocess_exec`/参数数组等无 shell 方式启动，不拼接 shell 命令字符串。
- 不向 FFmpeg 命令行传 Cookie。临时 CDN URL 不写日志，错误输出必须脱敏。

重连策略：

- 初次检测未开播：发出 `room_offline` 非重试错误并退出。
- 运行中 EOF、网络超时或 FFmpeg 非零退出：进入 `reconnecting`。
- 每次重新连接前重新调用 resolver 获取新 URL。
- 退避为 1、2、4、8、15、30 秒，之后保持 30 秒，直到用户停止。
- 一旦成功取得新 PCM，重置退避计数。
- 停止事件必须能中断退避等待。

### 6.5 `web_bot/asr/process_control.py`

职责：跨平台控制 worker 进程树，保证主服务退出或强制停止时不会留下 FFmpeg。

- Windows：使用系统 Job Object，并启用 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`；worker 加入该 Job 后，其 FFmpeg 后代也受同一生命周期约束。
- POSIX：使用独立 process group/session，停止时向整个进程组发送终止信号。
- 正常停止仍优先走 stdin 协议和 worker 的 `finally` 清理；进程树控制器只承担超时、崩溃和主进程退出兜底。
- 所有 PID/句柄操作必须校验归属，不能按模糊进程名批量结束系统中的其他 Python 或 FFmpeg 进程。
- 该模块隐藏平台差异，`manager.py` 不直接散布 `ctypes`、Job Object 或 signal 细节。

### 6.6 `web_bot/asr/manager.py`

职责：FastAPI 主进程内的 worker 生命周期管理器。

- 不导入 `faster_whisper`、CUDA 或 PyAV，保持主进程轻量。
- 使用 `sys.executable -m web_bot.asr.worker` 启动工作进程，并立即交给 `process_control.py` 管理。
- 使用异步任务分别读取 stdout 协议和 stderr 脱敏日志，避免管道阻塞。
- 保证单例：同一时刻只能有一个 worker。
- `start()` 非阻塞返回，状态先进入 `starting`。
- `stop()` 先发 stdin stop，等待最多 8 秒；超时后关闭对应进程树，等待并确认 worker 与 FFmpeg 均退出。
- worker 意外退出时更新 `last_error`，广播最终状态并清理句柄。
- FastAPI 关闭时必须调用 `stop()`，避免遗留 Python/FFmpeg 进程。

管理器不得复用或修改以下现有变量：

- `app.state.bot_running`
- `app.state.bot_tasks`
- `app.state.bot_instance`
- `bot_engine._output_queue`

## 7. FastAPI 接口设计

在 `web_bot/app.py` 中新增完全独立的 ASR 状态：

```text
app.state.asr_manager
app.state.asr_ws_clients
app.state.asr_recent_events   # 有界 deque，供刷新后恢复少量字幕
```

### 7.1 启动

`POST /api/asr/start`

请求：

```json
{"room_id": 123456}
```

- `room_id` 可省略；省略时使用当前 `live_robot_config.json` 中的直播间号。
- 只校验直播间号和 ASR 运行环境，不调用 `bot_engine.validate_config()`。
- ASR 不需要 DeepSeek API Key、bili_jct 或发送弹幕权限。
- Cookie 可从已有配置读取并经 stdin 传给 worker，但不得返回给前端。

成功响应：

```json
{"ok":true,"state":"starting","room_id":123456}
```

重复启动返回 `ok: false` 和可读错误，不创建第二个进程。

### 7.2 停止

`POST /api/asr/stop`

成功条件是 worker 和其 FFmpeg 进程都已经结束，而不只是发出了停止命令。

### 7.3 状态

`GET /api/asr/status`

```json
{
  "ok": true,
  "running": true,
  "state": "running",
  "room_id": 123456,
  "real_room_id": 123456,
  "model": "turbo",
  "last_error": null
}
```

允许的状态：

```text
stopped -> starting -> loading_model -> connecting -> running
                                      -> reconnecting -> running
任意活动状态 -> stopping -> stopped
任意活动状态 -> error -> stopped
```

### 7.4 WebSocket

`WS /ws/asr`

消息类型：

- `asr_status`：状态变化。
- `transcript`：最终字幕片段。
- `asr_system`：不含隐私的提示或警告。

新客户端连接后，先收到当前状态，再收到最多最近 100 条会话内字幕。服务端总缓冲上限为 200 条；停止时清空。慢客户端不能阻塞 worker 事件读取。

## 8. Web 页面设计

### 8.1 导航与页面

在 `web_bot/templates/index.html` 左侧导航新增“语音字幕”，对应 `page-asr`。页面沿用现有 `page-hero`、按钮和 `monitor-shell` 视觉体系，避免新建第二套组件风格。

页面包括：

- 标题和说明：“直接读取直播流并在本机识别人声”。
- 独立“启动监听”和“停止监听”按钮。
- 状态徽标：未启动、加载模型、连接直播、监听中、重连中、错误。
- 当前直播间显示。
- 字幕滚动区域，每条包含本地显示时间和文本。
- “清空页面字幕”按钮；只清浏览器 DOM，不影响后端会话。
- 空状态说明和首次模型下载可能较慢的提示。

弹幕监控页面按钮、状态徽标和日志内容保持原样。侧边栏底部现有机器人状态也保持只代表弹幕机器人，避免语义改变；ASR 状态只显示在语音字幕页。

### 8.2 JavaScript

在 `web_bot/static/js/app.js` 新增独立变量和函数：

```text
wsAsr
asrSubtitleCount
startAsr()
stopAsr()
updateAsrControls()
connectAsrWS()
handleAsrMessage()
appendSubtitle()
clearSubtitles()
```

要求：

- 启动前复用现有直播间输入规范化，但不自动启动弹幕机器人。
- WebSocket 断开后使用有限退避重连；页面隐藏时不得创建重复连接。
- 字幕 DOM 最多保留 500 条，超过时删除最早节点。
- 所有服务端文本用 `textContent` 插入，禁止使用 `innerHTML` 渲染字幕。
- 页面刷新后通过 `/api/asr/status` 和 `/ws/asr` 恢复状态。
- ASR JS 状态不能读写 `wsMonitor`、`logCount` 或弹幕按钮。

### 8.3 CSS

在 `web_bot/static/css/style.css` 复用现有监控区布局，新增最少的 `.subtitle-*` 样式：

- 字幕字号和行高优先可读性。
- 长文本自然换行。
- 时间列固定宽度。
- 运行、重连、错误状态颜色复用已有变量。
- 保持现有 640 px 和 920 px 响应式断点。

## 9. 状态、并发和背压规则

1. 主进程是 ASR 会话生命周期的唯一所有者。
2. worker 是 FFmpeg 进程的唯一所有者。
3. worker stdout 协议读取必须持续进行，不能等待浏览器客户端。
4. 浏览器广播使用有界缓冲；断开的客户端立即移除。
5. 音频推理队列容量固定为 2。推理落后时丢旧块并发出一次限频警告，不允许延迟无限增长。
6. WebSocket 没有客户端时 ASR 仍继续运行，但只保留有限最近字幕。
7. 重复点击启动、停止以及启动过程中停止都必须是幂等或返回明确状态。
8. 弹幕机器人和 ASR 同时运行时，彼此不得取消对方任务或替换对方队列。

## 10. 安全与隐私约束

- 不提交或打印 `live_robot_config.json` 中的 Cookie、API Key、bili_jct。
- 不记录完整临时直播流 URL；查询参数可能含有短期鉴权信息。
- worker 事件和 HTTP 错误只返回稳定错误码与脱敏描述。
- 不把 Cookie 放入进程参数、环境变量或 FFmpeg 参数；只通过 stdin 匿名管道传给 Python worker 的 resolver。
- 浏览器不接收 Cookie、播放 URL、FFmpeg 命令或内部异常堆栈。
- 字幕默认不落盘；测试日志也不得包含真实直播内容。
- 网络请求设置连接和读取超时，响应结构设置大小/类型保护。
- 仅用于用户有权访问的公开或已授权直播内容，并遵守平台条款。

## 11. 错误处理与用户提示

| 错误码 | 是否重试 | 页面提示 |
| --- | --- | --- |
| `invalid_room_id` | 否 | 直播间号无效 |
| `room_offline` | 否 | 当前直播间未开播 |
| `stream_resolve_failed` | 初始否/运行中是 | 无法获取直播播放地址 |
| `ffmpeg_not_found` | 否 | 未找到 FFmpeg，请检查运行环境 |
| `cuda_unavailable` | 否 | 未检测到可用 NVIDIA CUDA 环境 |
| `model_load_failed` | 否 | 语音模型加载失败 |
| `stream_disconnected` | 是 | 直播流中断，正在重连 |
| `worker_protocol_error` | 否 | 语音工作进程通信异常 |
| `worker_exited` | 否 | 语音工作进程意外退出 |

“首次下载模型”和“模型已经加载但正在连接直播”必须是不同状态，避免用户误以为卡死。

## 12. 逐文件修改范围

预计新增：

```text
web_bot/asr/__init__.py
web_bot/asr/protocol.py
web_bot/asr/stream_resolver.py
web_bot/asr/transcript.py
web_bot/asr/worker.py
web_bot/asr/process_control.py
web_bot/asr/manager.py
tests/asr/test_protocol.py
tests/asr/test_stream_resolver.py
tests/asr/test_transcript.py
tests/asr/test_process_control.py
tests/asr/test_manager.py
tests/asr/test_api.py
scripts/check_asr_runtime.py
environment.yml
```

预计修改：

```text
web_bot/app.py
web_bot/templates/index.html
web_bot/static/js/app.js
web_bot/static/css/style.css
.gitignore
```

首期不得修改：

```text
web_bot/bot.py（除非实施中发现共享 room-id 工具必须抽取；需先说明理由）
live_robot_gui.py
Live_robot_deepseek_v4_pro_room_memory_py38.py
pipi_live_chat_memories/**
用户当前 live_robot_config.json 内容
```

## 13. 实施顺序

后续实施计划应按以下依赖顺序展开，每一步都先写失败测试，再做最小实现：

1. 建立依赖清单、`.gitignore` 和无网络/GPU的测试骨架。
2. 实现协议类型、编解码和脱敏。
3. 用固定脱敏 JSON fixture 实现直播流 resolver。
4. 实现切块时间线与字幕去重。
5. 实现 worker 的 `--self-check` 和假音频输入模式，再接 FFmpeg 与 Whisper。
6. 实现跨平台进程树控制器，并验证 Windows Job Object/POSIX process group 的定向清理行为。
7. 实现 manager，并用假 worker 验证启动、停止、异常退出和超时强制终止。
8. 接入 FastAPI API 与 `/ws/asr`，保持现有 bot API 回归通过。
9. 添加字幕页面、前端状态和 DOM 上限。
10. 在 RTX 4070 机器上完成 CUDA、真实直播、并行运行、断流恢复和无孤儿进程验收。

任何一步失败时，先定位该层问题，不得通过放宽所有超时、关闭测试或把同步推理移回事件循环来规避。

## 14. 测试设计

### 14.1 自动化测试（默认不联网、不加载 GPU）

必须覆盖：

- 协议合法消息、缺字段、未知版本、非 JSON 行和超长行。
- 日志脱敏不会泄露 Cookie、`bili_jct`、API Key 或 URL 查询参数。
- resolver 对正常、未开播、缺字段、无候选格式、API 错误响应的处理。
- 去重算法处理完全重复、部分重叠、标点差异、空白和无重叠文本。
- manager 防止重复启动，正常停止，worker 崩溃，stdout 损坏和停止超时。
- ASR API 不依赖 DeepSeek 配置；bot 未运行时可以启动 ASR。
- bot 与 ASR 状态完全分离。
- WebSocket 首次状态与最近字幕回放。

建议命令（以最终依赖文件为准）：

```powershell
python -m pytest -q
python -m py_compile web_bot\app.py web_bot\asr\protocol.py web_bot\asr\stream_resolver.py web_bot\asr\transcript.py web_bot\asr\worker.py web_bot\asr\process_control.py web_bot\asr\manager.py
```

### 14.2 本机运行时自检

`scripts/check_asr_runtime.py` 必须以非敏感 JSON 输出以下检查：

- Python 版本满足要求。
- 能找到 FFmpeg 并读取版本。
- `faster_whisper` 和 CTranslate2 可以导入。
- CUDA 设备可见。
- `turbo` 模型可加载到 GPU（首次允许下载）。
- 一段运行时生成的短 PCM 测试音频可以完成一次推理调用；该检查验证执行链，不要求静音或测试音产生文字。

建议命令：

```powershell
python scripts\check_asr_runtime.py --model turbo
```

### 14.3 人工直播验收

1. 弹幕机器人停止时，启动 ASR，确认网页出现字幕。
2. 测量连续讲话从直播播放到字幕出现的延迟，稳定目标 5～8 秒，95% 场景不超过 10 秒。
3. 启动弹幕机器人和 ASR，运行至少 15 分钟，确认两者均有输出。
4. 单独停止弹幕机器人，ASR 继续运行。
5. 单独停止 ASR，弹幕机器人继续运行。
6. 临时断网后恢复，确认页面显示重连并重新出现字幕。
7. 刷新浏览器，确认 ASR 不被停止且页面恢复状态和有限字幕。
8. 停止 Uvicorn，确认任务管理器中没有本项目遗留的 worker 或 FFmpeg 进程。
9. 检查浏览器网络面板、终端日志和测试输出，确认没有 Cookie 或完整 CDN URL。

## 15. 完成定义

只有同时满足以下条件，才能声称第一阶段完成：

- 所有默认自动化测试通过。
- GPU 自检通过，明确记录实际 Python、FFmpeg、faster-whisper、CTranslate2、CUDA/cuDNN 版本。
- 真实直播人工验收通过，字幕延迟符合目标。
- ASR 和弹幕机器人可并行且独立停止。
- 断流能自动重新解析 URL 并恢复。
- 页面刷新不会误启动或误停止任一功能。
- Uvicorn 退出后无孤儿进程。
- diff 中没有 Cookie、API Key、bili_jct、真实临时 CDN URL或直播字幕样本。
- 未覆盖用户已有的未提交文件改动。
- 完成一次针对并发、进程清理、隐私泄漏和回归风险的代码审查。

## 16. Harness 执行约束

后续编码代理必须遵守：

1. 开始前运行 `git status --short`，把现有改动视为用户所有；只暂存本任务明确修改的文件。
2. 先检查是否存在 `AGENTS.md`/`AGENTS.override.md`，更近目录的规则优先。
3. 不读取、输出或重写不必要的敏感配置值。
4. 每个子任务要有明确失败测试、最小实现和验证结果；不得只凭代码阅读宣称通过。
5. 不做无关重构，不顺手迁移现有弹幕机器人架构。
6. 不在测试中访问真实 Bilibili 服务或下载模型；联网/GPU测试必须显式选择执行。
7. 新增依赖前说明用途；使用实际安装和自检结果固定版本。
8. 所有进程启动使用参数数组，禁止 `shell=True`。
9. 发生直播接口字段变化时只修改 resolver 层，不让 Bilibili 响应结构渗透到 API、manager 或 UI。
10. 每个阶段结束后检查 diff、运行相关测试，并记录命令和退出码。
11. 在最终交付前执行完整验证和代码审查，结论必须附最新命令输出证据。

## 17. 已知风险与缓解

| 风险 | 影响 | 缓解 |
| --- | --- | --- |
| Bilibili 内部播放接口变化 | 无法解析直播流 | 集中 resolver、结构校验、脱敏 fixture、稳定错误码 |
| 临时 URL 过期 | 播放中断 | 每次 worker 级重连都重新解析 |
| CUDA/cuDNN/CTranslate2 不匹配 | 模型无法加载 | Python 3.11 新环境、运行时自检、实际验证后固定版本 |
| 首次模型下载慢 | 用户误认为启动失败 | 独立 `loading_model` 状态和页面提示 |
| 推理速度低于实时 | 延迟不断增加 | 有界队列、丢最旧块、beam 1、turbo、GPU |
| 4 秒切块丢字或重复 | 字幕质量下降 | 0.8 秒重叠、纯函数去重、测试边界语料 |
| 停止时残留 FFmpeg | 占用网络/进程 | worker 所有权、finally 清理、Windows Job Object/POSIX process group、退出验收 |
| 敏感信息泄漏 | 账户风险 | stdin 传 Cookie、URL/Cookie 脱敏、无持久化、秘密扫描 |

## 18. 后续阶段接口预留

未来把主播语音融入机器人时，只允许消费已经发布的 `transcript` 事件，例如写入一个独立的有限上下文缓冲。不得让 `bot.py` 直接控制 FFmpeg、Whisper 或 ASR worker。

后续可能扩展：

- 字幕作为机器人上下文，但不立即触发回复。
- 主播/嘉宾说话人分离。
- 热词、主播名和游戏术语提示。
- 字幕持久化、搜索和摘要。

这些均不属于本设计的第一阶段验收范围。

## 19. 审阅决策

开始编写实施计划或业务代码前，需要用户确认：

- 接受统一迁移 Web 运行环境到 Python 3.11。
- 接受首期默认 `turbo / CUDA / float16 / 4.0 秒窗口 / 0.8 秒重叠`。
- 接受字幕不落盘、只转写全部人声、不接入 AI 回复。
- 接受一个服务实例只运行一个直播间的 ASR 会话。
