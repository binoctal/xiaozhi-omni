# 术语表

架构词条（ADR 0002 起生效）。一词一义，代码与文档统一用词。

## Channel（感知通道）

把外部世界的变化翻译成 Event 的入口。现状两路：`channels/db.py`（db-tail 感知新消息）、`channels/screen.py`（屏幕 OCR 兜底）。Channel 只负责"看见并翻译"——铸 Job、发事件，不做判断、不产出回复；主循环仍是 pull-based（诚实偏差，见 ADR 0002 S2 行）。对应参考项目 nonebot2 的 Adapter、chatgpt-on-wechat 的 Channel。

## Event（事件）

一次不可变的已发生事实（如"群里出现一条新消息""一次 @ 到达"）。事件只增不改，带完整来源信息（群、发送者、时间戳、原文）。判断和回复都在事件之后，不混进事件本身。

## EventBus（事件总线）

同步单线程的事件分发器：Channel 发布事件 → 总线按注册顺序投递给订阅者。不引异步、不加线程——微信风控面前宁可慢不可乱。

## StateStore（状态存储）

跨重启状态的唯一居所（answered / pending / pace）。落地为 append-only jsonl 审计流 + 启动重放。三句红线：一条 @ 至多一次尝试；重启零回放（启动清 pending，`db_backlog_seconds: 0`）；每句出口有因果链。

## Plugin（插件）

一个功能的完整自包含单元：tool schema + prompt 片段 + handler + 自带冷却。插件之间不互相 import；只通过注册表登记、通过事件和 StateStore 交互。加功能 = 加一个文件，不改核心。

## Registry（注册表）

插件登记处。brain 的 TOOLS / TOOL_RULE 从全部登记插件组装而来，不再是手维护的大字符串。

## CompositionRoot（组装根）

`bot.py` 收缩后的形态：读配置、建 Channel/总线/插件、起主循环。只组装不判断，约 200 行。

## Guard（全局兜底）

平台级最后防线（风控断言、速率上限、敏感信息脱敏）。插件自带冷却之外的全局兜底，宁可重复也不缺位。

## AuditLog（审计流）

StateStore 落盘的 append-only jsonl。每句 bot 出口都能回溯完整因果链：哪条事件 → 哪个判断 → 哪次出口。

## Egress（出口洋葱）

`core/egress.py`，bot 说话的唯一出口（ADR 0002 Q14）。五层顺序固定：脱敏→配速→风控断言→发送→审计。任何代码不得绕过它直发；旧直发点在 S3 逐一收编。

## 绞杀者迁移（Strangler Migration）

旧代码逐步被新架构包裹替代的迁移方式：一次一片、bot 全程不断服务、每片带回滚点。禁大爆炸重写。
