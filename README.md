# Live Robot Web

基于 FastAPI 的 B 站直播间 AI 机器人。项目只保留 Web 控制台版本，可在浏览器中完成扫码登录、机器人配置、弹幕监控、直播语音字幕和触发名语音对话。

## 主要功能

- B 站扫码登录与直播间配置
- 弹幕监听、AI 回复和房间记忆
- 独立启停的直播流语音字幕
- 中文、日语、英语及自动语言识别
- 可选识别提示词，用于专有名词和口头禅
- 默认关闭的触发名语音对话：识别到触发名后收集后续语句并生成弹幕回复
- Web 页面实时显示机器人日志、语音对话阶段和字幕

## 环境要求

- Windows 10/11
- NVIDIA 显卡及可用的 CUDA 驱动
- Conda

项目固定依赖见 `environment.yml`，当前 ASR 环境使用 Python 3.11、FFmpeg、faster-whisper 和 CTranslate2。

## 安装

```powershell
conda env create -f environment.yml
conda activate live-robot-asr
python -m playwright install chromium
```

如果 `live-robot-asr` 环境已经存在，可更新环境：

```powershell
conda env update -n live-robot-asr -f environment.yml --prune
```

## 启动 Web 控制台

```powershell
conda activate live-robot-asr
python -m uvicorn web_bot.app:app --host 127.0.0.1 --port 8010
```

浏览器打开 <http://127.0.0.1:8010>。

## 使用顺序

1. 在“登录”页面扫码登录。仅使用公开直播流字幕时通常不要求登录；发送弹幕回复需要有效登录状态。
2. 在“基本设置”中填写直播间和机器人触发名，保存配置。
3. 在“弹幕聊天”中启动机器人，查看弹幕和语音对话阶段。
4. 在“语音字幕”中选择识别语言，可填写识别提示词，然后启动监听。
5. 如需主播触发机器人回复，在基本设置中打开语音触发开关。该开关默认关闭，每一轮都必须重新说出触发名。

## 项目结构

```text
web_bot/                  Web 应用、机器人和 ASR 实现
scripts/                  环境与运行时检查脚本
tests/                    自动化测试
docs/                     设计与实施文档
pipi_live_chat_memories/  各直播间聊天记忆
live_robot_config.json    本地运行配置
environment.yml           Conda 环境定义
pytest.ini                Pytest 配置
```

## 测试

```powershell
conda activate live-robot-asr
python -m pytest -q
```

## 隐私与安全

`live_robot_config.json` 可能包含 DeepSeek API Key、B 站 Cookie 和 CSRF Token；`pipi_live_chat_memories/` 可能包含直播间对话内容。不要把真实凭据或私人记忆复制到公开仓库、日志或问题报告中。若凭据曾经提交到 Git 历史，应立即在对应平台轮换，单纯删除当前文件不能使历史中的凭据失效。
