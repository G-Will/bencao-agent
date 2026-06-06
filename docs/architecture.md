# 架构详解

## 1. 整体设计

```
┌──────────────────────────────────────────────────────┐
│                  LangGraph StateGraph                │
│                                                      │
│  START → guardrail → route → retrieve → generate    │
│                                              ↓       │
│                                        post_check → END
└──────────────────────────────────────────────────────┘
```

每一节点都是 `AgentState` 的 `dict` 变换,遵循 LangGraph 1.x 的 `TypedDict` 模式。

## 2. 节点职责

### 2.1 guardrail (前置)

- 入口:`run_guardrail(user_input)`
- 三层检查,优先级:
  1. **毒剧药** → `blocked=True, reason=toxic`,携带具体药物清单
  2. **开方请求** → `blocked=True, reason=prescription`
  3. **自述病证** → `blocked=False, reason=self_diagnosis`(仅标记,放行到下一节点)
- 阻断时,后续节点不再调 LLM,直接用 guardrail_message 返回

### 2.2 route (路由)

- 提取 `mentioned_herbs` (从 seed.py 全量 herb 列表做精确匹配)
- 推断 `query_type` ∈ {herb, formula, contrain, condition, general}
- 路由用规则,不调 LLM(省成本)

### 2.3 retrieve (检索)

- 调用 `HybridRetriever.search(query, k, filter_type, filter_herb)`
- 混合检索:
  - **BM25**:`tokenize(query) → rank_bm25 → top_n`
  - **Dense**:`BGE-M3.encode(query) → Qdrant.similarity_search → top_n`
  - **RRF 融合**:`score(d) = Σ 1/(k + rank_i(d))`
- 额外:用 `ContrainEngine.check_pairs(mentioned_herbs)` 触发禁忌自检
- 输出:`retrieved_summary`(给 LLM 看的格式化文本)

### 2.4 generate (LLM)

- 阻断时不调 LLM(走 guardrail_message 兜底)
- 拼装 system + human message
- system prompt 强制:
  - 角色:科普+安全
  - 不可:开方、剂量、断言根治
  - 必须:引用来源、提示禁忌、不诱导用药

### 2.5 post_check (后置)

- 二次扫描:用户输入含毒剧药 → 用统一 block 替换
- 扫描 LLM 输出:毒剧药 + 剂量数字 + 克 → 封掉
- 自述病证 → 追加"就医引导"块
- 默认 → 追加"通用安全尾巴"

## 3. 数据流细节

### 3.1 Document 结构

```python
Document(
    page_content="...",  # 知识正文
    metadata={
        "id": "herb-fuzi",
        "type": "herb",  # herb | formula | contrain | condition | concept
        "herb": "附子",
        "tags": "回阳救逆,补火助阳,散寒止痛,有毒",
        "source": "《中国药典》2020 / 《中药学》",
    },
)
```

### 3.2 Qdrant collection

- name: `herbal_kb`
- vector size: 1024
- distance: Cosine
- payload index: `type` / `herb`

### 3.3 BM25 索引

- 进程内,`rank_bm25.BM25Okapi`
- jieba 分词 + 注入中医药专有词词典
- 启动时一次性构建

## 4. 安全设计原则

1. **纵深防御**:Guardrail + 规则引擎 + system prompt + post_check,任一被绕过不影响整体
2. **结构化数据 > LLM 自由发挥**:禁忌规则不写进 prompt,直接代码检查
3. **失败安全**:任何节点失败都不暴露毒药剂量;LLM timeout/异常时降级到"请就医"
4. **可审计**:每条回复都标注来源,禁忌警示单独列出,易审查

## 5. 性能与成本

- Embedding 一次:32 文档 × ~2s/批(单线程) ≈ 10s
- BM25 检索:<100ms
- Dense 检索:<500ms(Qdrant embedded)
- LLM 调用:1 次/轮(单轮对话)
- 总响应时间:5-15s(取决于 LLM)

## 6. 后续扩展点

- 多轮对话:`AgentState.messages` 数组 + `add_messages` reducer
- 长期记忆:用户偏好(体质类型、过敏药) 持久化
- 增量入库:`ingest(only_new=True)` 检查已存在的 id
- 模型可换:DeepSeek → Qwen/GLM 只改 .env
- 接入医疗文献 API:pubmed/知网 摘要
