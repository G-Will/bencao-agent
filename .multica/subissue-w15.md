## 背景
W-14 优化总结中提到 `ingest()` 当前是"全量 upsert"简化实现(见 `src/bencao/retrieval/hybrid.py:97-100`),每次 `bencao ingest` 都会重新对所有文档做 embedding + upsert,既浪费 embedding 时间也拖慢索引重建。

## 目标
让 `ingest()` 默认走增量路径:
- Qdrant:scroll 出 collection 内已有的 `metadata.id`,只 upsert seed 中尚未出现的
- BM25:每次都从 seed 重建(进程内,毫秒级,数据量小)
- CLI:新增 `--only-new` 开关(默认 True),并在输出里区分"新增"和"跳过(已存在)"

## 验收
1. `bencao ingest` 第二次运行(无 seed 变化):增量路径生效,跳过所有已存在 ID,Qdrant 端不再触发 embedding
2. `bencao ingest` 在 seed 增加新条目后运行:仅新条目被 upsert,旧条目不动
3. `bencao ingest --force` 仍然走全量重建路径(行为不变)
4. 新增测试覆盖:
   - collection 不存在 → 全量写入
   - collection 存在 + 所有 ID 都已存在 → 跳过全部
   - collection 存在 + seed 含新 ID → 仅新 ID 被 upsert
5. `uv run --extra dev python -m pytest` 全部通过,新测试 ≥ 3 个

## 涉及文件
- `src/bencao/retrieval/hybrid.py`
- `src/bencao/cli.py`
- `tests/test_hybrid_incremental.py`(新增)
- `README.md`(CLI 章节补充)

## 不在本期
- 自动去重并清理已下架的种子(超出"增量"语义,放到后续 task)
- Qdrant 端的 payload 索引优化(本项目数据量小,不需要)
