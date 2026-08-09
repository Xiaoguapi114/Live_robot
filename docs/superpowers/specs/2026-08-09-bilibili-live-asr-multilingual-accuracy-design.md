# Bilibili 直播语音字幕多语言与准确率增强设计

## 目标

在不改变独立 ASR 子进程架构的前提下，为语音字幕增加中文、日语、英语和自动语言检测，并通过更稳妥的解码参数、较长音频窗口和可选提示词提升识别准确率。默认行为保持中文识别，目标显示延迟仍为约 5～10 秒。

## 范围

本次包含：

- 字幕页面提供“中文 / 日语 / 英语 / 自动识别”语言选择。
- 字幕页面提供可选的识别提示词输入框。
- 默认 `beam_size` 从 `1` 调整为 `5`。
- PCM 窗口从 `4.0` 秒调整为 `6.0` 秒，重叠从 `0.8` 秒调整为 `1.0` 秒。
- 启动 API、ASR 管理器和语音工作子进程传递并校验语言与提示词。
- 状态接口和 WebSocket 状态事件公开当前语言模式，但不公开提示词。

本次不包含：

- 不将模型切换为 `large-v3`，仍使用现有 `turbo / CUDA / float16`。
- 不做说话人分离、语种分段或逐词语言标注。
- 不持久化提示词，也不把提示词合并进机器人配置。
- 不改变弹幕聊天机器人的登录、启动或运行逻辑。

## 用户界面

语音字幕页在直播间输入框下增加：

1. 语言选择框，取值为：
   - `zh`：中文，默认值。
   - `ja`：日语。
   - `en`：英语。
   - `auto`：自动识别。
2. 可选提示词文本框，最多 500 个 Unicode 字符。提示文案说明适合填写主播名、游戏名、角色名和专有术语。

开始监听时，页面发送 `room_id`、`language` 和经过首尾空白清理的 `initial_prompt`。监听进行期间语言和提示词控件禁用，停止或启动失败后恢复。状态区域显示当前语言标签，例如“监听中 · 房间 123456 · 日语”。

## 接口与数据流

`POST /api/asr/start` 请求扩展为：

```json
{
  "room_id": 123456,
  "language": "ja",
  "initial_prompt": "主播名：示例；常用词：原神、提瓦特"
}
```

服务端规则：

- 缺少 `language` 时使用 `zh`，兼容旧页面和现有调用方。
- 只接受 `zh`、`ja`、`en`、`auto`；其他值返回 HTTP 400 和稳定错误码 `invalid_language`。
- 缺少 `initial_prompt` 时使用空字符串。
- `initial_prompt` 必须是字符串；清理首尾空白后最多 500 字符。类型错误或超长返回 HTTP 400 和稳定错误码 `invalid_initial_prompt`。
- 提示词只存在于当前子进程启动消息中，不进入管理器快照、公开状态、WebSocket 事件或日志。

`AsrManager.start` 扩展为：

```python
async def start(
    room_id: int,
    cookie: str = "",
    language: str = "zh",
    initial_prompt: str = "",
) -> dict:
```

管理器做纵深校验，保存当前公开语言模式，将语言和提示词写入子进程 `start` 消息。快照、启动响应和状态事件增加 `language`，不增加 `initial_prompt`。

子进程将语言映射为 faster-whisper 参数：

| 页面/API 值 | `model.transcribe(language=...)` |
| --- | --- |
| `zh` | `"zh"` |
| `ja` | `"ja"` |
| `en` | `"en"` |
| `auto` | `None` |

非空提示词通过 `initial_prompt` 传给 `model.transcribe`；空提示词传 `None`。其余参数保持 `vad_filter=True`、`condition_on_previous_text=False` 和 `word_timestamps=False`。

## 准确率与延迟配置

固定默认配置调整为：

```text
model=turbo
device=cuda
compute_type=float16
beam_size=5
sample_rate=16000
window=6.0s
overlap=1.0s
```

6 秒窗口为模型提供更完整的短句上下文，1 秒重叠降低切句边界丢字概率。4070 8GB 显存继续使用现有 `turbo` 模型，不新增运行环境或依赖。自动模式按每个音频窗口检测主导语言；短暂夹杂的外语专有词仍应优先通过提示词改善。

## 状态、安全与错误处理

- 公开状态中的 `language` 只能是四个允许值之一，非法或缺失值回退为 `zh`。
- 提示词不会出现在状态、错误消息、日志、字幕或重放缓冲中。
- ASR 的既有同源控制、房间号校验、Cookie 隔离、敏感信息清理和进程树回收保持不变。
- 已运行时再次启动仍返回 `already_running`，不会用新语言或提示词静默替换当前会话。
- 自动检测失败、推理失败和直播流重连继续使用现有错误与重试机制。

## 测试策略

所有生产修改遵循测试先行：

- `tests/asr/test_transcript.py`：验证 6 秒窗口、1 秒重叠以及连续窗口起点。
- `tests/asr/test_worker.py`：验证默认 `beam_size=5`；四种语言映射；非空/空提示词的准确 Whisper 参数；非法参数不会启动 FFmpeg 或模型推理。
- `tests/asr/test_manager.py`：验证语言和提示词写入启动消息；公开状态包含语言但不包含提示词；非法值被拒绝。
- `tests/asr/test_api.py`：验证请求默认值、白名单、提示词类型/长度、稳定错误码、状态净化和提示词不泄露。
- `tests/web/test_asr_page.py`：验证控件、请求负载、运行时禁用、停止后恢复、四种语言标签以及静态资源缓存键更新。
- 最后运行完整测试套件、Python 编译检查和 `git diff --check`。

## 验收标准

- 用户可以为每次独立字幕会话选择中文、日语、英语或自动识别。
- 未选择时保持中文，不破坏现有调用。
- 提示词可选、最多 500 字符，并且不通过任何公开状态或日志泄露。
- Whisper 收到所选语言、`beam_size=5` 和提示词；音频窗口为 6 秒、重叠为 1 秒。
- 弹幕机器人功能和 ASR 独立生命周期保持不变。
- 全部自动化测试和静态验证通过。
