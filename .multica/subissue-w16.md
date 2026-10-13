## 背景
本草智能体目前只有 CLI(`bencao chat` / `bencao ask` / `bencao status` / `bencao doctor`)。绝大多数真实用户(中医爱好者、患者家属、初学者)不会主动打开终端,需要 Web UI 入口才能扩大覆盖面。README 也提到这是后续可扩展方向。

## 目标
新增一个 Gradio(或 Streamlit)Web UI,提供:
- 单轮问答框,沿用 CLI 的 `run_with_state` 流水线(Graph + 检索 + 安全检查)
- 流式输出(支持首 token 后清 spinner + 续写)
- 历史会话侧栏(可清空、可切换)
- 显示检索来源(doc 摘要,模拟 CLI 的 `--show-source`)
- 一键运行 `bencao doctor` 入口(可作为独立 tab)
- `bencao web` 命令启动;可选 `--host` / `--port` / `--share`(share 仅 Gradio 支持)

## 验收
1. `uv run bencao web` 在 127.0.0.1:7860 启动 Gradio UI
2. UI 至少包含:"问点什么" 输入框 + 流式回答区 + 历史侧栏 + 检索来源面板
3. 沿用 CLI 的 `agent.graph.run_with_state`,安全检查不可绕过
4. README 增加"Web UI"章节,含启动命令和截图占位
5. `pyproject.toml` 把 `gradio` 加到 dependencies(锁定版本)
6. 现有测试仍全绿(UI 不引入回归)

## 涉及文件
- `src/bencao/web.py`(新增,Gradio 入口)
- `src/bencao/cli.py`(新增 `cmd_web` 子命令)
- `pyproject.toml`(加 gradio 依赖)
- `README.md`(新增"Web UI"章节)

## 不在本期
- 部署到公网(Lark-Apps / HuggingFace Spaces 集成放后续)
- 多用户登录 / 会话隔离(单进程 demo 即可)
- 移动端响应式深度优化(Gradio 默认即可)
