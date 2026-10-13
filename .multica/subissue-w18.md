## 背景
本草智能体的种子知识库(`seed.py`)覆盖 32 条核心条目(常用药/方剂/禁忌/病证),足以回答入门级问题,但**深度临床证据、最新药典、中医药典籍原文**等需要外部权威文献支撑(《中国药典》、《中药大辞典》、知网/万方/PubMed 摘要)。当前 LLM 只能基于 seed + 自身训练回答,可能编造引用。

## 目标
为 `retrieve` 节点增加"外部文献检索"通道(可关闭):
- 新增 `src/bencao/literature/` 子包,内含:
  - `base.py`:`LiteratureClient` 抽象接口
  - `local.py`:本地 stub 实现(返回固定几条示例条目,确保离线 demo 仍可跑)
  - `remote_xxx.py`(可选,本期只放占位 + 接口)
- 配置:`Settings.enable_literature: bool = False`(默认关闭,避免影响默认用户体验)
- 集成:`retrieve` 节点在启用时,把文献结果合并到 `retrieved_docs`,BM25 + Dense 同样参与排序
- 新增 `bencao literature status` 子命令显示当前启用的客户端

## 验收
1. `Settings.enable_literature=False` 时,行为与今天完全一致(默认路径不变)
2. `Settings.enable_literature=True` 时,`retrieve` 节点追加本地 stub 客户端返回的 2-3 条文献,且不破坏现有 BM25/Dense 排序
3. `bencao literature status` 输出"客户端: local stub / 启用: True/False"
4. 新增测试覆盖:
   - LiteratureClient 接口可用,local stub 返回 ≥ 1 条
   - enable=False 时不调用 literature 客户端
5. README 增加"扩展:外部文献"章节,说明如何接入真实 API

## 涉及文件
- `src/bencao/literature/__init__.py`(新增)
- `src/bencao/literature/base.py`(新增)
- `src/bencao/literature/local.py`(新增)
- `src/bencao/agent/nodes/retrieve.py`(集成)
- `src/bencao/cli.py`(新增 `cmd_literature`)
- `tests/test_literature.py`(新增)
- `README.md`

## 不在本期
- 知网/万方/PubMed 的真实 API 接入(需要 API 凭证,本期先把通道打通)
- 文献元数据存到 Qdrant(规模小,运行时拉取即可)
- 反爬与限流处理(真实接入时再考虑)
