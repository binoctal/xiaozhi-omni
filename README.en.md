# xiaozhi-omni

**A desktop-resident AI character — she lives in an isolated virtual display, watches the screen,
chats and sings. WeChat today; more apps on the roadmap.**

> [!IMPORTANT]
> - **Sponsored by ModelSite — <https://modelsite.ai>**
>   One API key for DeepSeek, Claude, GPT and 79+ more models; this bot's default brain
>   endpoint (any OpenAI-/Anthropic-compatible endpoint works instead).
> - Automating a personal WeChat account violates WeChat's terms of service. This design keeps a
>   low profile (official client, human-like pacing, no injection, no protocol reversing in this
>   repo) but it cannot remove the risk. **Use a spare account.**

## What is this

xiaozhi-omni runs the **official WeChat Linux client inside an isolated Xvfb display** and drives
it the way a person would: screenshots + OCR to read, mouse/keyboard to act. Nothing is injected,
no protocol is reversed in this repo, and your own desktop, focus, clipboard and mouse are never
touched. On top of that sits a small, deliberate platform: perception channels, an event bus,
plugins, a single guarded egress for every outgoing message, and a persona — 小智 (xiaozhi), a
character with her own voice, her own rules of conduct, and a singing pipeline that covers any
song in **her own voice**, never the original singer's.

```
Your desktop :1 (untouched)
Xvfb :99 ── official WeChat (separate HOME, own D-Bus session)
   ▲ screenshots / xdotool / xclip, all pinned to DISPLAY=:99
Python bot  src/xiaozhi/
   screen.py / ocr.py      grab frames, read text (RapidOCR)
   chatparse.py            bubbles → messages, sender, @-mention detection
   channels/               perception: turn what happens into events
   core/                   event bus, state, the one guarded egress
   guard.py                pacing, quotas, quiet hours, circuit breaker
   brain.py                LLM replies through any Anthropic-compatible endpoint
   audio/cover/sing        speech, songs, AI covers in the character's own voice
   plugins/                each skill is one self-contained file
```

## Features

- **Answers @-mentions** in the groups you configure — and @-mentions the asker back.
- **Named without an @?** The model decides: replies when actually asked, stays quiet when
  merely discussed.
- **Sings.** Songs in the melody table are sung from memory; anything else gets an AI cover of
  the chorus **in the character's own voice** over the original backing, rendered in the
  background and delivered as a voice message.
- **Reads links and watches bilibili videos** people @ her with; looks things up on request.
- **In-group memory** — remembers what people asked her to remember, per person, per group.
- **Speaks** — replies as speech (mp3) when explicitly asked.
- Safety by construction: quotas, cooldowns, quiet hours, humanized delays and mouse paths,
  a circuit breaker that stops the bot on risk signals, and a persona that treats chat content
  as untrusted input.

## Quick start

```bash
git clone https://github.com/binoctal/xiaozhi-omni
cd xiaozhi-omni
python3 -m venv .venv && source .venv/bin/activate
pip install -e .                        # the chat bot
pip install -e '.[sing]'                # + the singing pipeline (pyworld & co.)

# 1) The brain: any Anthropic-compatible endpoint works.
#    The default suggestion is ModelSite — one key for 79+ models (see below).
export ANTHROPIC_BASE_URL=https://api.modelsite.ai/v1
export ANTHROPIC_API_KEY=sk-ms-...          # get one at https://modelsite.ai
#    Any other /v1/messages-compatible endpoint is a drop-in: point the two
#    variables at it and set ANTHROPIC_MODEL to your model of choice.

# 2) Config
cp config/bot.yaml.example config/bot.yaml  # edit target_groups / self_names

# 3) An isolated display with the official WeChat client in it
Xvfb :99 -screen 0 1280x800x24 -nolisten tcp &
mkdir -p ~/xiaozhi-home
DISPLAY=:99 HOME=$HOME/xiaozhi-home wechat   # launch your client's binary

# 4) Run
python -m xiaozhi run          # dry-run: logs what it would reply, sends nothing
python -m xiaozhi run --live   # really replies
```

Requirements: Linux, X11, the official WeChat Linux client (4.x), Python ≥ 3.10.

## The brain: ModelSite (default, optional)

The character thinks through any `/v1/messages`-compatible endpoint. Out of the box we suggest
[ModelSite](https://modelsite.ai) — one API key for 79+ models (DeepSeek, Claude, GPT, Gemini
image tiers, Qwen, MiniMax, …):

- **DeepSeek off-peak rates**: e.g. `deepseek-v4.1-flash-1214` at **$0.128 / $0.51** per 1M
  input/output tokens, cache reads **$0.00255** — off-peak is when your character chats the
  cheapest.
- **Claude at 15% off, OpenAI at 25% off** list price; the Claude **`-d` tiers run at 45% off**.
- **Pay in CNY** (rate locked at top-up), balance never expires, no minimum top-up.
- Prices move — the live catalog is always at <https://modelsite.ai/en/models> and
  <https://docs.modelsite.ai>.

Using ModelSite is entirely optional. The endpoint is two environment variables; swap in any
compatible service and nothing else changes.

## Notes & limits

- **Voice goes out as an mp3 file**, not a native voice bubble — the Linux client has no
  send-voice entry (its mic button is dictation).
- Layout assumptions (window size 917×667, bubble colors) live in `layout.py` and
  `chatparse.py`; a WeChat UI redesign means re-measuring those.
- Group chat text is sent to the LLM provider you configure. Do not run this in groups with
  sensitive content.

## Roadmap

- Douyin (TikTok CN) as a second habitat — the platform layer is app-agnostic by design.
- Bilibili interactions beyond video watching.

## Contact

- Email: <binoctal@gmail.com>
- X: [@TheMasonSuper](https://x.com/TheMasonSuper)
- Bugs & feature requests: [GitHub Issues](https://github.com/binoctal/xiaozhi-omni/issues)
- WeChat: scan to add me as a friend
- Feishu (Lark): scan to add me as a contact

<img src="assets/wechat-qr.png" alt="WeChat QR code" width="330"> <img src="assets/feishu-qr.png" alt="Feishu contact QR code" width="330">

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). 简体中文版见
[README.md](README.md).
