# 中草药安全用药助手 (Herbal Medicine Safety Assistant)

> ⚠️ **本项目仅用于药理科普与安全用药学习,不可作为诊疗依据。任何用药决策请咨询执业中医师/中药师。**

一个基于 **LangGraph 1.0 + LangChain 1.0** 的中草药 RAG Agent,提供:

- 📚 **药理科普** —— 单味药/方剂的性味归经、功效主治、用法用量
- ⚠️ **配伍禁忌** —— 十八反、十九畏、妊娠/特殊人群禁忌
- 🩺 **病证科普** —— 常见病证在中医上的一般认识(不替代面诊)
- 🚫 **安全护栏** —— 毒剧药/开方请求/自述病证 多层拦截

## 🎯 核心特性

### 1. 多层安全护栏(Guar drail)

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

### 2. 混合检索

- **BM25**(rank-bm25 + jieba) —— 精确匹配药名/方名
- **Dense**(BAAI/bge-m3,1024 维多语言) —— 语义检索
- **RRF 融合** —— 兼顾两条通路
- **元数据过滤** —— 按 `type`(herb/formula/contrain/condition/concept)与 `herb` 名

### 3. 结构化规则引擎

内嵌:
- 18 条**十八反**配对(半蒌贝蔹及攻乌 / 藻戟遂芫俱战草 / 诸参辛芍叛藜芦)
- 8 条**十九畏**配对
- 妊娠禁用/慎用(分别列出具体药材)
- 老人/儿童/哺乳期 慎用清单

每次 LLM 回复前,系统自动用规则引擎检查用户提到的药材,触发时强制注入警示。

## 🚀 快速开始

### 1. 安装依赖

```bash
# 装 uv(如未装):brew install uv
uv sync
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env,填入 LLM API key(任选一个兼容 OpenAI 协议的端点)
```

`.env` 默认指向 **DeepSeek**(`https://api.deepseek.com`),亦可改为:
- **Qwen DashScope**:`https://dashscope.aliyuncs.com/compatible-mode/v1`
- **GLM 智谱**:`https://open.bigmodel.cn/api/paas/v4/`
- **OpenAI**:`https://api.openai.com/v1/`

### 3. 启动 Qdrant(任选其一)

**方式 A:本地 embedded(推荐,零依赖)** —— 默认配置,数据存到 `./.qdrant_data/`

**方式 B:Docker 起 Qdrant 服务** —— 修改 `.env`:
```bash
# 注释掉 QDRANT_LOCATION
# QDRANT_URL=http://localhost:6333
docker run -d -p 6333:6333 qdrant/qdrant
```

### 4. 导入种子知识库(首次)

```bash
uv run herbal ingest
```

种子数据含 **32 条**知识:17 herb / 6 formula / 3 contrain / 4 condition / 2 concept。

### 5. 启动 CLI

```bash
# 交互式
uv run herbal chat

# 单次提问
uv run herbal ask "什么是归脾汤?"
uv run herbal ask "半夏和附子能一起用吗?"
```

## 🏗️ 架构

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
              │                  │  提取 mentioned_herbs
              └────────┬─────────┘
                       ▼
              ┌──────────────────┐
              │  3. Retrieve     │  BM25 + Dense → RRF 融合
              │   + 自检禁忌     │  规则引擎检查 mentioned_herbs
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
                 │ User Output │
                 └─────────────┘
```

详见 [docs/architecture.md](docs/architecture.md)。

## 🧪 测试

```bash
uv run --extra dev pytest
```

**77 项测试** 覆盖:
- 19 种毒剧药 100% 命中
- 18 条十八反 + 8 条十九畏 配伍检查
- 妊娠/老人/儿童/哺乳 特殊人群
- Guardrail 入口优先级
- 种子数据完整性

## 📁 项目结构

```
herbal-medicine/
├── data/                           # 外部数据
├── src/herbal/
│   ├── config.py                   # 配置(.env)
│   ├── cli.py                      # CLI 入口
│   ├── guardrails/                 # 安全护栏
│   │   ├── toxic.py                # 毒剧药黑名单
│   │   ├── diagnosis.py            # 开方/自述病证识别
│   │   ├── contrains.py            # 十八反/十九畏/妊娠规则
│   │   └── pipeline.py             # Guardrail 入口
│   ├── knowledge/                  # 知识库
│   │   ├── seed.py                 # 32 条种子数据
│   │   └── loader.py               # 转 LangChain Document
│   ├── retrieval/                  # 检索
│   │   ├── bm25.py                 # BM25 + jieba
│   │   ├── qdrant_client.py        # Qdrant 工厂
│   │   └── hybrid.py               # 混合 + RRF
│   ├── llm/                        # 模型
│   │   ├── chat.py                 # DeepSeek/Qwen 统一入口
│   │   └── embeddings.py           # BGE-M3
│   └── agent/                      # Agent
│       ├── state.py                # AgentState
│       ├── graph.py                # 状态机编排
│       └── nodes/
│           ├── guardrail.py
│           ├── route.py
│           ├── retrieve.py
│           ├── generate.py
│           └── post_check.py
└── tests/                          # 回归测试
```

## 🔒 安全声明

本项目内嵌:
- **毒剧药黑名单**(马兜铃酸类、附子、雷公藤、生半夏等) → 强制拦截
- **十八反/十九畏规则引擎** → 配伍硬约束
- **妊娠/特殊人群规则库** → 个体化提醒
- **后置校验** → 拦截 LLM 自由发挥的违规输出

但请注意:
- 规则库基于《中国药典》《中药学》等公开资料整理,可能存在版本差异
- 不能替代执业中医师/中药师的当面辨证
- 用户请始终在医师指导下用药

## 🛣️ 后续可扩展

- [ ] 知识库更新机制(支持 CSV/Excel 批量导入)
- [ ] 长期记忆(用户偏好的证型、过敏史)
- [ ] Web UI(Gradio / Streamlit)
- [ ] 多轮对话(将 `AgentState.messages` 持久化)
- [ ] 文献引用 RAG(接入中国知网/万方摘要)
- [ ] 离线检测(本地 LLM 替换 DeepSeek)
- [ ] 副作用/不良反应 专项模块

## 📜 License

仅供学习与研究使用。**严禁**用于任何商业医疗行为。
