<div align="center">

# 🌿 本草智能体

### Bencao Agent — Chinese Herbal Medicine Safety Learning Assistant

**配伍禁忌硬约束 · 多层安全护栏 · 中文场景**

> 站在《本草纲目》的肩膀上,守住用药安全的底线。

![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)
![LangGraph 1.0](https://img.shields.io/badge/LangGraph-1.0-orange.svg)

</div>

> ⚠️ **本草智能体仅用于药理科普与安全用药学习,不可作为诊疗依据。任何用药决策请咨询执业中医师/中药师。**

**本草智能体** 是一个基于 **LangGraph 1.0 + LangChain 1.0** 的中草药 RAG Agent,提供:

- 📚 **药理科普** —— 单味药/方剂的性味归经、功效主治、用法用量
- ⚠️ **配伍禁忌** —— 十八反、十九畏、妊娠/特殊人群禁忌
- 🩺 **病证科普** —— 常见病证在中医上的一般认识(不替代面诊)
- 🚫 **安全护栏** —— 毒剧药/开方请求/自述病证 多层拦截

### 看看它在做什么

```text
$ uv run bencao ask "半夏和附子能一起用吗?"

🙋 (你): 半夏和附子能一起用吗?

   🔍 安全检查中 → 分析查询意图 → 检索知识库 → 生成回答

🤖 半夏与附子属于"十八反"配对,《中国药典》明确列为禁忌。
  两者同用可能增加毒性,临床上需极其谨慎,普通人不应自行配伍。
  如有相关用药需求,请咨询执业中医师。

  ── 来源:《中国药典》《中药学》 ──
```

---

## 目录

- [核心特性](#-核心特性)
- [快速开始](#-快速开始)
- [CLI 命令参考](#-cli-命令参考)
- [架构](#-架构)
- [测试](#-测试)
- [项目结构](#-项目结构)
- [故障排查](#-故障排查)
- [安全声明](#-安全声明)
- [参考资料](#-参考资料)
- [后续可扩展](#-后续可扩展)
- [License](#-license)

---

## 🎯 核心特性

### 1. 多层安全护栏 (Guardrail)

**绝不**会做的事:
- ❌ 给出毒剧药(附子、关木通、雷公藤等)的剂量或自服建议
- ❌ 针对个人具体病情"开方"
- ❌ 建议"停用西药,改吃中药"
- ❌ 断言"能根治"

**会**做的事:
- ✅ 解释药理(来源、炮制、配伍意义)
- ✅ 提示配伍禁忌(强制性)
- ✅ 自述病证时引导就医
- ✅ 在回答末尾追加"就医引导"安全尾巴

**纵深防御四道闸**:Guardrail 前置拦截 → Route 提取 mentioned_herbs → Retrieve 阶段自检禁忌 → Post-check 最后兜底;任一被绕过不影响整体。

### 2. 混合检索

- **BM25**(`rank-bm25` + `jieba`,内置中医药专有词词典) —— 精确匹配药名/方名
- **Dense**(`sentence-transformers`,默认 `BAAI/bge-small-zh-v1.5` 512 维;可选 `BAAI/bge-m3` 1024 维多语言) —— 语义检索
- **RRF 融合** —— 兼顾两条通路
- **元数据过滤** —— 按 `type`(herb/formula/contrain/condition/concept)与 `herb` 名

### 3. 结构化规则引擎

内嵌:
- **23 条十八反**配对(以单个药对计,覆盖歌诀中所有药材组合:半/蒌/贝/蔹/及 反 乌头类,藻/戟/遂/芫 反 甘草,诸参/辛/芍 反 藜芦)
- **8 条十九畏**配对(硫黄-朴硝、巴豆-牵牛、丁香-郁金、川乌-犀角、牙硝-三棱、官桂-石脂、人参-五灵脂、水银-砒霜)
- **妊娠禁忌**:17 条禁用 + 17 条慎用
- **特殊人群**:老人 7 / 儿童 7 / 哺乳期 5

每次 LLM 回复前,系统自动用规则引擎检查用户提到的药材,触发时强制注入警示。
禁忌规则不写进 prompt —— **直接代码检查**,不被 LLM 自由发挥绕过。

### 4. 毒剧药黑名单

按四类划分,共 **42 项**:
- **马兜铃酸类** (6):关木通、广防己、青木香、天仙藤、马兜铃、细辛
- **乌头碱类** (8):附子、川乌、草乌、天雄、乌头、附片、盐附子、黑顺片
- **剧毒类** (21):雷公藤、砒霜、雄黄、朱砂、斑蝥、蟾酥、巴豆、芫花、甘遂、大戟、洋金花、雪上一枝蒿…
- **生品类** (7):生半夏、生南星、生附子、生川乌、生草乌、生白附子、生天南星

出现黑名单中的药材 → **直接阻断**,绝不给出剂量或自服建议。

---

## 🚀 快速开始

### 0. 前置依赖

- **Python ≥ 3.12**(本项目用 `pyproject.toml` 锁定)
- **uv**(推荐)或 pip
- 可选:Docker(若要走 Qdrant 服务模式)

```bash
# 装 uv(如未装)
brew install uv
# 或:curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 1. 克隆与安装

```bash
git clone git@github.com:G-Will/bencao-agent.git bencao-agent
cd bencao-agent
uv sync                       # 安装运行依赖
uv sync --extra dev           # 如要跑测试,加上 dev extras
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env,填入 LLM API key
```

`.env` 默认指向 **DeepSeek**(`https://api.deepseek.com`),`.env.example` 已列出 5 个可选项,任选其一填入 key:

| 提供方 | BASE_URL | 推荐模型 | 备注 |
|---|---|---|---|
| **DeepSeek** | `https://api.deepseek.com` | `deepseek-chat` | 中文理解强,价格低(默认) |
| **Qwen DashScope** | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-plus` | 阿里通义千问 |
| **GLM 智谱** | `https://open.bigmodel.cn/api/paas/v4/` | `glm-4-plus` | 智谱 |
| **OpenAI** | `https://api.openai.com/v1/` | `gpt-4o-mini` | 海外 |
| **MiniMax** | `https://api.minimaxi.com/v1` | `minimax/MiniMax-M3` | 见下方陷阱 ❶ |

> ❶ **MiniMax 陷阱**:必须是 `api.minimaxi.com`(API 域名)。如果误用 `platform.minimaxi.com`(营销站),会返回 HTML 并报 `NotFoundError`。

**Embedding 模型**(`.env` 中的 `EMBEDDING_MODEL`):

| 模型 | 维度 | 体积 | 首次下载 | 适用 |
|---|---|---|---|---|
| `BAAI/bge-small-zh-v1.5` | 512 | ~100 MB | ~1 min | **默认**,CPU 够用,中文好 |
| `BAAI/bge-m3` | 1024 | ~2.3 GB | ~10 min | 多语言,语义更强,需更多内存 |

`EMBEDDING_DEVICE` 可填 `cpu` / `cuda` / `mps`(Apple Silicon 加速)。

### 3. 启动 Qdrant(任选其一)

**方式 A:本地 embedded(推荐,零依赖)** —— 默认配置,数据存到 `./.qdrant_data/`

```bash
# .env 中:
QDRANT_LOCATION=./.qdrant_data
QDRANT_COLLECTION=bencao_kb
```

**方式 B:Docker 起 Qdrant 服务**

```bash
# .env 中:注释掉 QDRANT_LOCATION,启用 QDRANT_URL
# QDRANT_LOCATION=./.qdrant_data
QDRANT_URL=http://localhost:6333

docker run -d -p 6333:6333 qdrant/qdrant
```

### 4. 导入种子知识库(首次)

```bash
uv run bencao ingest                  # 增量入库:只 upsert seed 中尚未存在的 ID
uv run bencao ingest --force          # 强制重建:删 collection,全量写入
uv run bencao ingest --all            # 全量 upsert(不重建 collection,覆盖已有)
```

种子数据共 **32 条**:17 herb / 6 formula / 3 contrain / 4 condition / 2 concept。
首次会同时触发 embedding 模型下载,看到 `🔧 加载知识库索引(首次较慢...)` 是正常的。

### 5. 启动 CLI

```bash
# 交互式(支持 ↑↓ 历史 / ←→ 光标,历史存到 ~/.bencao_history)
uv run bencao chat

# 单次提问
uv run bencao ask "什么是归脾汤?"
uv run bencao ask "半夏和附子能一起用吗?"

# 调试模式:打印 query_type / mentioned_herbs / triggered_contrains
uv run bencao ask "附子怎么吃?" --debug
```

> CLI 带流式输出 + 阶段文案("安全检查中 → 分析查询意图 → 检索知识库 → 生成回答 → 最终检查") + 转圈 spinner,首 token 到达时自动续行。

---

## 🛠 CLI 命令参考

```
bencao
├── ingest [--force | --all]   构建/重建知识库索引(默认增量,只 upsert 新 ID)
├── ask <question> [--debug] [--show-sources]   单次提问
│       --debug         打印 query_type / mentioned_herbs / triggered_contrains
│       --show-sources  同时打印检索到的文档前 200 字(便于核对知识来源)
├── chat                  交互式对话(支持上下文记忆)
│       /examples       显示可问示例
│       /history        显示当前对话上下文
│       /clear          清空本轮对话上下文(保留历史)
│       q / quit        退出
├── web [--host HOST] [--port PORT] [--share]   启动 Gradio Web UI(默认 127.0.0.1:7860)
├── status                查看 LLM/Embedding/Qdrant 配置与索引状态(只读,不发网络请求)
├── doctor                诊断环境:env → embedding → Qdrant → LLM 网络连通性
└── profile {show|set|unset|clear}   用户偏好(过敏 + 体质 + 备注,本地 JSON)
└── literature {status|search}   外部文献通道(本地 stub + 抽象接口,默认关闭)
```

所有命令启动时都会:
- 自动清理 Qdrant 残留的 `.lock` 文件(若上一次崩溃)
- 检测 embedding 模型是否已完整下载,已下载则切到离线模式
- 预热 retriever(把 Qdrant client 拉起,索引准备好)

**多轮对话上下文**:`bencao chat` 会在 session 内记住最近 3 轮对话,作为 LLM 上下文提示;不参与检索/安全逻辑。退出时自动清空(不落盘到 `~/.bencao_history`)。可用 `/clear` 显式清空。

---

## 🌐 Web UI

为不熟悉终端的用户提供 Gradio Web 界面,**与 CLI 共享同一套 agent.graph 流水线**(guardrail → route → retrieve → generate → post_check),安全护栏与检索逻辑零绕过。

### 启动

```bash
# 默认监听 127.0.0.1:7860
uv run bencao web

# 自定义端口/暴露到局域网
uv run bencao web --host 0.0.0.0 --port 7860

# 生成 72 小时公网链接(Gradio share,需要外网)
uv run bencao web --share
```

启动后浏览器打开 `http://127.0.0.1:7860` 即可。

### 界面分区

| 区域 | 功能 |
|---|---|
| **左侧对话区** | Gradio Chatbot + 输入框 + 提交按钮 + 示例点击区 |
| **当前阶段指示** | 🛡安全检查 → 🧭分析意图 → 📚检索知识库 → ✨生成回答 → 🔍最终复核 |
| **📚 检索来源** | 列出本轮检索到的所有文档(`[1] type=herb name=附子 source=seed`) |
| **🔬 诊断信息** | query_type / mentioned_herbs / triggered_contrains / guardrail 状态 |
| **🗂 多轮上下文** | 显示 session 内最近 6 轮对话(折 3 轮),与 CLI /history 等价 |

### 斜杠命令

Web 输入框内直接输入(同 CLI):

- `/examples` — 列出可问示例
- `/clear` — 清空多轮上下文
- `/history` — 查看当前多轮上下文

### 验证

- `uv run bencao web` 后浏览器访问 `http://127.0.0.1:7860`
- 输入"什么是归脾汤?" → 流式回答 + 右侧检索来源出现 1 条 formula 文档
- 输入"半夏和附子能一起用吗?" → 诊断信息出现 `triggered_contrains: 十八反`
- 关闭浏览器 → Web session 退出(多轮上下文不落盘)

### 安全与一致性

- 所有 Web 提问走 `agent.graph.run_with_state`,与 CLI 完全相同
- Guardrail / route / retrieve / generate / post_check 五节点不变
- 不引入新的生成路径,不引入新的检索路径
- 毒剧药阻断、配伍禁忌触发、安全尾巴追加均复用 CLI 逻辑

---

## 👤 用户偏好

记录用户的**体质、过敏药材、备注**,让再次提问时得到贴合自身情况的安全提醒。

存储位置:`~/.bencao/profiles.json`(本地 JSON,无外部依赖)。

### 命令

```bash
# 查看
uv run bencao profile show

# 设置(append 模式,可多次 --allergy)
uv run bencao profile set --allergy "附子" --allergy "半夏"
uv run bencao profile set --constitution "阳虚" --constitution "气虚"
uv run bencao profile set --notes "曾对何首乌过敏"

# 移除特定项
uv run bencao profile unset --allergy "半夏"
uv run bencao profile unset --constitution "阳虚"
uv run bencao profile unset --notes           # 清空备注

# 清空整个 profile
uv run bencao profile clear
```

### 行为

- 提问时若 `mentioned_herbs` 与 `profile.allergies` **命中**,回答末尾**追加软提醒**:

  > ⚠️ **过敏提醒**:您登记对「附子」过敏。本次回答涉及这些药材,请结合自身情况留意,如出现皮疹/呼吸困难等不适,请立即停用并就医。

- 提醒仅是**软提示**,**不**替代 `post_check` 的硬护栏:
  - 毒剧药阻断、配伍禁忌触发、就医引导依然 100% 生效
  - Guardrail 已阻断的提问**不**追加过敏提醒(用户已被拒,无需再提)

### 安全约束

- 偏好只追加软提醒,**不**降低任何安全护栏
- 偏好**不**参与检索打分、不参与 LLM prompt 中的"权威信息"(仅在回答末尾追加)
- 偏好文件损坏 / 缺失 → 视为空偏好(CLI 永不因此启动失败)
- 偏好写入采用**原子写**(先 `.tmp` 再 `rename`),崩溃不留半文件

### 不在本期

- 多用户 / 云端同步(本地 JSON 即可,够 demo)
- 自动从对话抽取偏好(NLP 抽取需要更严谨,放后续)
- 加密存储(本地 demo,假设用户机器可信)

---

## 📚 扩展:外部医学文献

本草智能体的种子知识库覆盖 32 条核心条目(常用药/方剂/禁忌/病证),足以回答入门级问题。
**深度临床证据、最新药典、中医药典籍原文**等需要外部权威文献支撑。

本期为后续接入**知网 / 万方 / PubMed** 等真实 API 铺好通道(默认关闭,不改变默认 UX)。

### 命令

```bash
# 查看当前启用状态
uv run bencao literature status

# 测试本地 stub 客户端检索(不依赖 ENABLE_LITERATURE 配置,直接调 local_stub)
uv run bencao literature search "附子 半夏" -k 3
```

### 启用外部文献通道

在 `.env` 里设置:

```bash
ENABLE_LITERATURE=true
```

重启 CLI / Web 即可。**默认 `False`,不改变默认 UX。**

### 工作机制

| 阶段 | 行为 |
|---|---|
| `enable_literature=False`(默认) | `retrieve_node` 不实例化任何 LiteratureClient,行为与之前完全一致 |
| `enable_literature=True` | `retrieve_node` 调 `LocalStubLiteratureClient.search(query, k=3)`,把返回的 `LiteratureDoc` 转成 langchain `Document`,**追加**到 `retrieved_docs` 与 `retrieved_summary`(不替换现有 BM25 + Dense 检索结果) |
| 客户端不可用 / 调用异常 | 静默跳过 + 打印警告到 stderr,不阻断主流程 |

### 抽象接口

```python
# src/bencao/literature/base.py
class LiteratureClient(ABC):
    name: str  # "local_stub" / "remote_cnki" / ...
    def search(self, query: str, k: int = 3) -> list[LiteratureDoc]: ...
    def is_available(self) -> bool: ...
```

接入真实 API(知网/万方/PubMed)只需:

1. 继承 `LiteratureClient`,实现 `search` 与 `is_available`
2. 在 `retrieve_node._maybe_fetch_literature()` 里替换 `LocalStubLiteratureClient()` 为新客户端
3. 配置 API key(`.env`)+ 处理反爬/限流

### 不在本期

- 知网 / 万方 / PubMed 的真实 API 接入(需要 API 凭证,本期先把通道打通)
- 文献元数据存到 Qdrant(规模小,运行时拉取即可)
- 反爬与限流处理(真实接入时再考虑)

---

## 🏗 架构

```
                 ┌─────────────┐
                 │ User Input  │
                 └──────┬──────┘
                        ▼
              ┌──────────────────┐
              │  1. Guardrail    │  毒剧药?开方?自述病证?
              │   (前置拦截)     │  阻断/放行 + 标记
              └────────┬─────────┘
                       ▼
              ┌──────────────────┐
              │  2. Route        │  query_type: herb/formula/contrain/condition/general
              │                  │  提取 mentioned_herbs(全量 herb 列表精确匹配)
              └────────┬─────────┘
                       ▼
              ┌──────────────────┐
              │  3. Retrieve     │  BM25 + Dense → RRF 融合
              │   + 自检禁忌     │  ContrainEngine.check_pairs(mentioned_herbs)
              └────────┬─────────┘
                       ▼
              ┌──────────────────┐
              │  4. Generate     │  LLM(强制 system prompt:
              │   (LLM 综合)     │  科普角色 + 不开方 + 引用源)
              └────────┬─────────┘
                       ▼
              ┌──────────────────┐
              │  5. Post-check   │  再扫毒剧药剂量串 + 通用安全尾巴
              │   (最后兜底)     │
              └────────┬─────────┘
                       ▼
                 ┌─────────────┐
                 │ User Output │  ← 流式输出,首 token 到时清 spinner
                 └─────────────┘
```

每一节点都是 `AgentState`(`TypedDict`)的字典变换,遵循 LangGraph 1.x 模式。详见 [docs/architecture.md](docs/architecture.md)。

**Document 结构**:

```python
Document(
    page_content="...",
    metadata={
        "id": "herb-fuzi",
        "type": "herb",   # herb | formula | contrain | condition | concept
        "herb": "附子",
        "tags": "回阳救逆,补火助阳,散寒止痛,有毒",
        "source": "《中国药典》2020 / 《中药学》",
    },
)
```

---

## 🧪 测试

```bash
uv run --extra dev pytest
# 跑特定文件:uv run --extra dev pytest tests/test_contrains.py -v
# 看覆盖率:uv run --extra dev pytest --cov=bencao
```

**94 项测试**,覆盖:
- 19 种代表性毒剧药在 `parametrize` 测试中 100% 命中
- 23 条十八反 + 8 条十九畏 配伍检查
- 妊娠禁用/慎用 + 老人/儿童/哺乳 特殊人群
- Guardrail 三层入口优先级
- 种子数据完整性(structure / content / format)
- Route 路由节点(query_type 推断 + mentioned_herbs 长名优先去重)
- Generate 节点(history 多轮上下文提示)
- Post-check 兜底(毒药覆盖 / 安全尾巴追加)
- HybridRetriever.ingest 维度不匹配 → 自动重建

`pytest-asyncio` 用 `asyncio_mode = "auto"`,无需手动 mark。

---

## 📁 项目结构

```
bencao-agent/
├── data/                           # 外部数据(预留)
├── src/bencao/
│   ├── config.py                   # 配置(.env via pydantic-settings)
│   ├── cli.py                      # CLI 入口(argparse + prompt-toolkit)
│   ├── cli_loading.py              # 阶段 spinner(unicode 动画)
│   ├── guardrails/                 # 安全护栏
│   │   ├── toxic.py                # 毒剧药黑名单(42 项,分四类)
│   │   ├── diagnosis.py            # 开方/自述病证识别
│   │   ├── contrains.py            # 十八反(23) / 十九畏(8) / 妊娠 / 特殊人群
│   │   └── pipeline.py             # Guardrail 入口(三层串联)
│   ├── knowledge/                  # 知识库
│   │   ├── seed.py                 # 33 条种子数据
│   │   └── loader.py               # 转 LangChain Document
│   ├── retrieval/                  # 检索
│   │   ├── bm25.py                 # BM25 + jieba + 中医药词词典
│   │   ├── qdrant_client.py        # Qdrant 工厂(embedded / server)
│   │   └── hybrid.py               # 混合 + RRF 融合
│   ├── llm/                        # 模型
│   │   ├── chat.py                 # DeepSeek/Qwen/GLM/OpenAI/MiniMax 统一入口(OpenAI 协议)
│   │   └── embeddings.py           # BGE 加载 + 离线缓存检测
│   └── agent/                      # Agent
│       ├── state.py                # AgentState(TypedDict)
│       ├── graph.py                # LangGraph 状态机编排
│       └── nodes/
│           ├── guardrail.py        # 调用 guardrails.pipeline
│           ├── route.py            # 规则路由(query_type + mentioned_herbs)
│           ├── retrieve.py         # HybridRetriever.search
│           ├── generate.py         # LLM 综合 + 阶段回调
│           └── post_check.py       # 毒剧药再扫 + 安全尾巴
├── docs/
│   └── architecture.md             # 架构详解
└── tests/                          # 回归测试(4 文件 / 77 用例)
```

---

## 🔧 故障排查

### 首次启动很慢 / 卡在"加载知识库索引"

正常 —— 第一次会从 HuggingFace 下载 embedding 模型。
- `bge-small-zh-v1.5` 约 100 MB,1 分钟左右
- `bge-m3` 约 2.3 GB,10 分钟左右

如果网络受限,在 `.env` 中加:
```bash
HF_ENDPOINT=https://hf-mirror.com
```

### `Qdrant 残留锁` 警告

上一次进程崩溃可能留下 `.qdrant_data/.lock`。
**本项目启动时自动检测并清理**(`cli._try_clear_qdrant_lock`),如需手动清:
```bash
lsof .qdrant_data/.lock   # 确认没有进程占用
rm -f .qdrant_data/.lock
```

### MiniMax 报 `NotFoundError` / 返回 HTML

误用了营销站域名。`.env` 必须是:
```bash
LLM_BASE_URL=https://api.minimaxi.com/v1
```
**不要**用 `platform.minimaxi.com`(那是营销站,会返回 HTML)。

### 不知道哪里出问题

直接跑诊断:
```bash
uv run bencao doctor
```
会逐项检查 .env / API key / embedding 缓存 / Qdrant 索引 / LLM 网络,给出可操作的修复提示。

### 切换 embedding 模型后检索报错

切换 `EMBEDDING_MODEL`(如 `bge-small-zh-v1.5` 512 维 → `bge-m3` 1024 维)后,旧 Qdrant 集合维度不匹配。本项目 `ingest` 会**自动检测并重建**,无需 `bencao ingest --force`。
若仍遇到问题:
```bash
uv run bencao ingest --force
```

### LLM 调用失败 / 401 / 超时

1. 检查 `.env` 中 `LLM_API_KEY` 是否有值(不要保留 `sk-your-xxx` 占位符)
2. 切换到不同 provider 验证(比如 DeepSeek → Qwen)
3. `LOG_LEVEL=DEBUG` 看更详细的栈

### `ModuleNotFoundError: bencao`

`src` 没在 `sys.path` 上。请用 `uv run` 启动(它会自动配置),不要直接 `python cli.py`。
或者 `pip install -e .` 让 `bencao` 包可被 import。

### 中文乱码 / 终端不显示 spinner

`cli_loading.py` 用的是 unicode 块字符。请确保:
- macOS Terminal / iTerm2 默认 UTF-8
- Windows 用 Windows Terminal + `chcp 65001`

---

## 🔒 安全声明

本项目内嵌:
- **毒剧药黑名单**(马兜铃酸类、附子类、生品类、剧毒类,共 42 项) → 强制拦截
- **十八反(23) / 十九畏(8) 规则引擎** → 配伍硬约束
- **妊娠/特殊人群规则库** → 个体化提醒
- **后置校验** → 拦截 LLM 自由发挥的违规输出

但请注意:
- 规则库基于《中国药典》《中药学》等公开资料整理,可能存在版本差异
- 不能替代执业中医师/中药师的当面辨证
- 用户请始终在医师指导下用药

**本项目作者不为任何因使用本项目产生的医疗决策负责。**

---

## 📚 参考资料

- 《中华人民共和国药典》(2020 版)
- 《中国药典临床用药须知》(中药饮片卷)
- 国家药品监督管理局公告(马兜铃酸、关木通、广防己等)
- 中医药高等教育规划教材《中药学》
- 十八反歌诀:"本草明言十八反,半蒌贝蔹及攻乌,藻戟遂芫俱战草,诸参辛芍叛藜芦"
- 十九畏歌诀:"硫黄畏朴硝,水银畏砒霜,狼毒畏密陀僧,巴豆畏牵牛,丁香畏郁金,川乌/草乌畏犀角,牙硝畏三棱,官桂畏石脂,人参畏五灵脂"

---

## 🛣 后续可扩展

- [ ] 知识库更新机制(支持 CSV/Excel 批量导入)
- [ ] 长期记忆(用户偏好的证型、过敏史)
- [ ] Web UI(Gradio / Streamlit)
- [ ] 多轮对话(将 `AgentState.messages` 持久化)
- [ ] 文献引用 RAG(接入中国知网/万方摘要)
- [ ] 离线检测(本地 LLM 替换 DeepSeek)
- [ ] 副作用/不良反应 专项模块

---

## 📜 License

本项目以 **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0)** 协议授权。完整条款见 [LICENSE](LICENSE),法律全文: <https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.txt>。

> ⚠️ **本项目仅供学习与研究使用。** 任何诊疗决策请咨询执业中医师/中药师,不要把本项目的输出当作医疗建议。

### 中文简要(非法律文本,以 LICENSE 英文版为准)

**定位**:学习与研究用途。

**你可以**:
- ✅ 阅读代码、跑 demo、做实验
- ✅ 为了学习目的而修改、再分发(需保留署名)
- ✅ 基于本项目做学习用的衍生作品(也必须用本协议)

**你不能**:
- ❌ 商用 —— 不得用于任何商业目的(包括但不限于售卖、嵌入商业产品、提供付费服务)
- ❌ 删掉原作者署名
- ❌ 用比本项目更宽松的协议再分发衍生作品

**不提供**:
- ❌ 任何担保 —— 软件"按原样"提供
- ❌ 作者对使用本软件造成的任何损失负责

### 医疗安全提示(非 License 条款)

- 本项目是**科普/学习工具**,不能替代执业中医师/中药师的当面辨证
- 规则库基于《中国药典》《中药学》公开资料,可能存在版本差异
- 任何用药决策请咨询执业医师
