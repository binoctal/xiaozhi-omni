# xiaozhi-omni

**住在屏幕里的 AI 角色——她住在一块隔离的虚拟显示屏里，看得见画面、聊得了天、唱得了歌。今天是微信，路线图上还有更多应用。**

> [!IMPORTANT]
> - **由 ModelSite 赞助 —— <https://modelsite.ai>**
>   一个 key 用 DeepSeek、Claude、GPT 等 79+ 模型；也是本项目的默认大脑端点
>   （可换任意 OpenAI/Anthropic 兼容端点）。
> - 自动化个人微信账号违反微信服务条款。本设计保持低调（官方客户端、拟人节奏、不注入、本仓库不含协议逆向），但不能消除风险。**请用小号。**

## 这是什么

xiaozhi-omni 把**官方微信 Linux 客户端跑在一块隔离的 Xvfb 显示屏里**，像人一样驱动它：
截图 + OCR 读消息，鼠标键盘做操作。不注入、本仓库不含协议逆向，你自己的桌面、焦点、
剪贴板、鼠标一概不被触碰。在此之上是一个刻意做小的平台：感知通道、事件总线、插件、
唯一的受控出口（每句出去的话都过同一道门），以及一个角色——小智，有自己的声音、自己
的行为边界，还有一条唱歌管线：任何歌都用**她自己的声音**翻唱，绝不用原唱人声。

```
你的桌面 :1（不被触碰）
Xvfb :99 ── 官方微信（独立 HOME、自己的 D-Bus 会话）
   ▲ 截图 / xdotool / xclip，全部钉在 DISPLAY=:99
Python 主体  src/xiaozhi/
   screen.py / ocr.py      抓帧、认字（RapidOCR）
   chatparse.py            气泡 → 消息、发送者、@识别
   channels/               感知通道：把发生的事翻译成事件
   core/                   事件总线、状态、唯一受控出口
   guard.py                配速、配额、静默时段、断路器
   brain.py                走任意 Anthropic 兼容端点的大脑
   audio/cover/sing        语音、点歌、用角色自己的声音翻唱
   plugins/                每个技能一个自包含文件
```

## 功能

- **回 @**：在你配置的群里，被 @ 必回，且回时 @ 回对方。
- **叫了名字没 @**：交给模型判断——真在问、在叫才回，只是聊起不回。
- **唱歌**：旋律表里的歌清唱；别的歌后台用她自己的声音翻唱副歌（约一分半），
  做好以语音消息发出。
- **读链接、看 bilibili 视频**；按请求查资料。
- **群内记忆**：按人按群，只记本人让记的事。
- **说话**：对方明说要语音时，以 mp3 回复。
- 天然安全设计：配额、冷却、静默时段、拟人延迟与鼠标轨迹、风险信号断路器、
  把群聊内容当不可信输入的人设。

## 快速开始

```bash
git clone https://github.com/binoctal/xiaozhi-omni
cd xiaozhi-omni
python3 -m venv .venv && source .venv/bin/activate
pip install -e .                        # 聊天 bot 本体
pip install -e '.[sing]'                # + 唱歌管线（pyworld 等）

# 1) 大脑：任意 Anthropic 兼容端点皆可。默认建议 ModelSite——
#    一个 key 用 79+ 模型（见下）。
export ANTHROPIC_BASE_URL=https://api.modelsite.ai/v1
export ANTHROPIC_API_KEY=sk-ms-...          # 到 https://modelsite.ai 领取
#    其它 /v1/messages 兼容端点即插即用：改这两个变量、设 ANTHROPIC_MODEL 即可。

# 2) 配置
cp config/bot.yaml.example config/bot.yaml  # 改 target_groups / self_names

# 3) 隔离显示屏 + 官方微信
Xvfb :99 -screen 0 1280x800x24 -nolisten tcp &
mkdir -p ~/xiaozhi-home
DISPLAY=:99 HOME=$HOME/xiaozhi-home wechat   # 启动你机器上的微信客户端

# 4) 跑
python -m xiaozhi run          # 干跑：只记日志，不发消息
python -m xiaozhi run --live   # 真回
```

环境要求：Linux、X11、官方微信 Linux 客户端（4.x）、Python ≥ 3.10。

## 大脑：ModelSite（默认建议，可选）

角色通过任意 `/v1/messages` 兼容端点思考。开箱默认建议
[ModelSite](https://modelsite.ai)——一个 API key，79+ 模型（DeepSeek、Claude、GPT、
Gemini 图像档、Qwen、MiniMax……）：

- **DeepSeek 闲时费率**：如 `deepseek-v4.1-flash-1214` 每 1M tokens 输入/输出
  **$0.128 / $0.51**，缓存读 **$0.00255**——闲时聊天最便宜。
- **Claude 8.5 折、OpenAI 7.5 折**；Claude **`-d` 档一律 45 折**。
- **人民币充值**（充值时锁汇率）、余额不过期、无最低充值。
- 价格会变——实时目录见 <https://modelsite.ai/en/models> 与 <https://docs.modelsite.ai>。

用不用 ModelSite 完全可选。端点就是两个环境变量，换成任何兼容服务，其余一切不变。

## 说明与限制

- **语音以 mp3 文件发出**，不是原生语音气泡——Linux 客户端没有发送语音入口
  （它的麦克风按钮是听写）。
- 布局假设（窗口 917×667、气泡颜色）在 `layout.py` 和 `chatparse.py`；微信改版需要
  重新量这些数。
- 群聊文本会发给你配置的 LLM 服务方。不要在有敏感内容的群里运行。

## 路线图

- 抖音作为第二栖息地——平台层天生与应用无关。
- bilibili 交互超出看视频的部分。

## 联系

- 邮箱：<binoctal@gmail.com>
- X：[@TheMasonSuper](https://x.com/TheMasonSuper)
- Bug 与功能请求：[GitHub Issues](https://github.com/binoctal/xiaozhi-omni/issues)
- 微信：扫码加好友
- 飞书：扫码添加联系人

<img src="assets/wechat-qr.png" alt="微信二维码" width="330"> <img src="assets/feishu-qr.png" alt="飞书联系人二维码" width="330">

## 许可

Apache-2.0——见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。English version: [README.en.md](README.en.md).
