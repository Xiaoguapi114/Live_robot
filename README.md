# Live Robot

> 让直播间多一个会看弹幕、能接梗、还听得懂主播点名的 AI 小伙伴。

Live Robot 是一个运行在本地浏览器里的 Bilibili 直播间 AI 机器人。它把扫码登录、直播间配置、AI 人格、弹幕监控和实时语音字幕放进同一个 Web 控制台：普通弹幕可以按策略触发回复，主播也可以直接喊出机器人的名字，用语音发起一轮对话。

![Live Robot Web 控制台](output/playwright/live-bot-overview.png)

## 能做什么

- **实时追踪弹幕**：连接直播间后，在网页中持续显示观众消息、系统状态和机器人回复。
- **像直播间观众一样聊天**：通过人设提示词、触发频率、上下文和回复长度，让机器人形成稳定的说话风格。
- **保留房间记忆**：按直播间保存聊天记录，让回复能够接住前文和直播间里的老梗。
- **生成直播语音字幕**：使用 `faster-whisper` 独立监听直播音频，支持中文、日语、英语和自动识别。
- **听到名字就回应**：开启语音点名后，主播说出触发名，机器人会收集后续语句、生成回复并发送到弹幕。
- **管理多个 API Key 档案**：Key 保存在 Windows 凭据管理器中，不以明文写入配置文件，也不会通过配置接口返回浏览器。
- **一页完成操作**：扫码登录、基础配置、人格设定、高级策略、弹幕日志和语音字幕都集中在 Web 控制台。

```mermaid
flowchart LR
    A[直播间弹幕] --> B[触发策略与房间记忆]
    C[直播音频] --> D[faster-whisper]
    D --> E[实时字幕]
    D --> F[触发名检测]
    B --> G[AI 模型]
    F --> G
    G --> H[生成并发送弹幕回复]
```

## 界面效果

下面的消息和字幕为演示数据，界面来自程序的实际运行页面。

### 弹幕监控

观众弹幕、机器人回复、连接状态和语音对话阶段会实时汇集到同一个日志窗口。

![弹幕监控界面](output/playwright/live-bot-monitor.png)

### 实时语音字幕

字幕功能可以单独启停；识别提示词适合填写主播昵称、游戏名和其他容易听错的专有名词。

![实时语音字幕界面](output/playwright/live-bot-captions.png)

## 运行环境

完整功能建议使用：

- Windows 10/11
- Conda
- NVIDIA 显卡及可用的 CUDA 驱动（语音字幕需要）
- 能够访问 Bilibili 直播间与所配置 AI 服务的网络

项目依赖已经锁定在 [`environment.yml`](environment.yml) 中，当前环境使用 Python 3.11、FFmpeg 7.1、CUDA 12.4、cuDNN 9、FastAPI、faster-whisper 和 CTranslate2。

## 快速开始

### 1. 创建环境

```powershell
conda env create -f environment.yml
conda activate live-robot-asr
```

环境已经存在时，可直接同步依赖：

```powershell
conda env update -n live-robot-asr -f environment.yml --prune
conda activate live-robot-asr
```

### 2. 检查语音识别运行时

```powershell
python scripts/check_asr_runtime.py
```

如果还要验证模型能否在显卡上正常加载：

```powershell
python scripts/check_asr_runtime.py --load-model
```

首次加载 `turbo` 模型时，若本地没有缓存，可能需要下载模型文件。

### 3. 启动 Web 控制台

```powershell
python -m uvicorn web_bot.app:app --host 127.0.0.1 --port 8010
```

浏览器打开 <http://127.0.0.1:8010>。服务默认只监听本机地址，不会主动暴露到局域网。

## 第一次使用

1. 打开“人格设定”，新建一个 API Key 档案；再到“基本配置”确认 Base URL 和模型名称。
2. 打开“账号登录”，使用 Bilibili 客户端扫描二维码。只看公开直播流字幕时通常不必登录；发送弹幕必须有有效登录状态。
3. 在“基本配置”填写直播间号或完整直播链接，设置机器人昵称、触发名和忽略关键词，然后保存。
4. 按需要调整“高级配置”中的触发频率、发送间隔、记忆范围和回复长度。
5. 打开“弹幕监控”并启动机器人；要看语音字幕，再进入“语音字幕”选择语言并启动监听。

如果需要语音点名回复，请在“基本配置”打开“启用主播语音点名回复”，并同时运行机器人和语音字幕。每一轮对话都需要重新说出触发名，最小回复间隔可以单独设置。

## 常用配置说明

| 配置区域 | 用途 |
| --- | --- |
| 模型服务 | 设置 OpenAI 兼容的 Base URL、模型名称与 API Key 档案 |
| Bilibili 直播间 | 接受纯数字房间号或完整直播链接；扫码登录后自动填入 Cookie |
| 机器人行为 | 设置昵称、多个触发名、忽略关键词和语音回复间隔 |
| 思考模式 | 控制是否启用推理、推理强度、超时与最大输出 Tokens |
| 触发与发送 | 控制累计多少条弹幕后回复、参考多少条上下文以及发送节奏 |
| 记忆与回复 | 控制短期记忆、持久化记忆目录、上下文上限与回复字数 |
| 语音字幕 | 选择识别语言，并用提示词提高昵称和专有名词的识别率 |

## 项目结构

```text
Live_robot/
├─ web_bot/                  # FastAPI 应用、机器人、前端与 ASR 实现
│  ├─ asr/                  # 直播流解析、识别进程、字幕协议与生命周期
│  ├─ static/               # 页面样式、脚本、Logo 与本地背景图
│  └─ templates/            # Web 控制台页面
├─ scripts/                  # 环境与运行时检查脚本
├─ tests/                    # 单元、接口、集成与浏览器测试
├─ docs/                     # 设计与实施文档
├─ pipi_live_chat_memories/  # 按直播间保存的聊天记忆
├─ live_robot_config.json    # 本地运行配置（已加入 .gitignore）
└─ environment.yml           # Conda 环境定义
```

## 测试

运行完整测试前，先安装 Playwright 使用的 Chromium：

```powershell
conda activate live-robot-asr
python -m playwright install chromium
python -m pytest -q
```

只修改普通 Python 逻辑时，也可以先运行对应目录或单个测试文件，例如：

```powershell
python -m pytest tests/asr -q
```

## 数据与凭据安全

DeepSeek API Key 通过网页设置后保存在当前 Windows 用户的凭据管理器中。


## 使用说明

本项目是非官方直播辅助工具，仅用于合法的学习、研究和直播互动。使用时请遵守所在地法律法规及平台规则，并在发布 AI 生成内容前进行人工复核。Bilibili 及其他第三方名称、商标、接口和素材的权利归各自权利人所有。
