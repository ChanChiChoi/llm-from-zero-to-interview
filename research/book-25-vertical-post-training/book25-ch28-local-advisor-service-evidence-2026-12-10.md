# 第28章本地建议服务：研究与项目证据（2026-12-10）

## 本轮问题

项目已有用于候选比较的脚本，但没有把冻结 checkpoint 变成一个可从本地 HTTP 调用的受审阅服务。当前 task contract 只批准人工客服内部流程建议；`approved_menu_recommendation` 尚无完整动作状态边和审批规则。服务接口因此应如何绑定所选模型、复用行为提示、验证输入并保留人工控制？

## 一手技术来源

1. [FastAPI Request Body](https://fastapi.tiangolo.com/tutorial/body/) 说明将 Pydantic 模型声明为请求体后，框架解析 JSON、校验类型并生成 JSON Schema/OpenAPI 定义。本项目用严格 Pydantic schema 限定内部会话字段；这只验证形状，不判断策略是否正确。
2. [FastAPI Handling Errors](https://fastapi.tiangolo.com/tutorial/handling-errors/) 描述 `RequestValidationError` 及其默认处理入口。本项目自定义响应，仅返回路径/错误类型，避免把对话正文回显到客户端。
3. [Transformers Chat Templating](https://huggingface.co/docs/transformers/main/chat_templating) 说明 chat 模型的消息列表应交给 tokenizer 的 `apply_chat_template`，生成时用 `add_generation_prompt=True` 标记 assistant 起始位置。服务复用现有 `source_prompt` 构建器及被选模型 tokenizer 的模板，避免自制 Qwen token 字符串。
4. [FastAPI Run a Server Manually](https://fastapi.tiangolo.com/deployment/manually/) 说明 FastAPI 需由 ASGI server（如 Uvicorn）运行，也提醒部署还涉及 TLS、重启、进程数与资源。当前服务固定单 worker、默认绑定 loopback；它不是生产发布或公开网络部署方案。
5. [FastAPI on PyPI](https://pypi.org/project/fastapi/) 当前页面列出的版本为 0.166.0；[Uvicorn on PyPI](https://pypi.org/project/uvicorn/) 列出的版本为 0.56.0。仓库新增服务依赖固定到这两个版本，以便用户本地复现；安装和兼容情况仍需在目标容器确认。

## 本仓库的项目边界

- [项目合同](../../projects-25-vertical-post-training/customer-support-workflow/project-charter-v0.1.md)规定模型只面向人工客服，不直接回复消费者，也不连接支付、退款、账户或订单修改工具。
- [任务与行为合同](../../projects-25-vertical-post-training/customer-support-workflow/contracts/task-behavior-contract-v0.2.md)明确多个 target mode 不可混并，且动作菜单建议尚未打开；[角色卡](../../projects-25-vertical-post-training/customer-support-workflow/contracts/role-card-v0.1.md)要求区分客户陈述与已核验系统事实，不把未知规则补成政策。
- 现有 [response prompt builder](../../projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_sft_behavioral_response.py) 只使用 `customer`/`agent` 可见上下文，并要求模型回答客服同事的问题。服务复用该函数，目标模式只接受 `assistant_behavioral_response`。
- [第27章 selection record](../../projects-25-vertical-post-training/customer-support-workflow/contracts/checkpoint-selection-record.template.json) 及审计器能够验证 frozen 人工选择。服务只使用该记录所选候选；LoRA 适配器或合并 checkpoint 的哈希必须与选择记录绑定。
- 安全与行为政策当前仍是学习项目草案，红队输入也未获批。服务固定把每个生成结果标为候选草稿并要求人工审核；没有声称模型/服务自动完成风险分类、安全拦截或业务动作授权。

## 证据边界与待验证项

本轮基于官方框架文档、PyPI 发布页面、当前任务合同及仓库代码静态设计。没有安装服务依赖、读取实际模型权重、启动 HTTP server、发送请求、测 GPU/延迟/并发或执行故障演练。FastAPI schema、哈希门和本地绑定均是静态实现承诺，目标容器需实际启动后逐项记录。当前没有冻结 selection record，故服务尚无可加载 checkpoint，也没有生产安全结论。
