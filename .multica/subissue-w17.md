## 背景
README 的"后续可扩展"章节提到了"长期记忆"——记录用户的体质/证型/过敏史等偏好,让再次访问的用户得到更贴合的科普与安全提示(W-14 优化总结里也列为下一阶段目标)。当前实现里 `AgentState.history` 仅作 prompt 上下文,**会话结束即丢**。

## 目标
引入"用户偏好持久化"机制:
- 数据模型:`UserProfile { user_id, constitution: list[str], allergies: list[str], notes: str }`
- 存储:本地 JSON 文件 `~/.bencao/profiles.json`(不引入外部 DB)
- CLI:`bencao profile show|set|clear` 子命令(查看/修改/清空偏好)
- Graph:`route_node` 把当前 query 里的提及药材 vs `UserProfile.allergies` 比对,若命中则在回答里追加提醒("⚠️ 您登记对 X 过敏,请格外留意 Y …")
- 安全:即使有偏好,**毒剧药剂量、个性化开方依然拒绝**(guardrail 不让步)

## 验收
1. 新增 `src/bencao/user_profile.py`,含 `UserProfile` dataclass + JSON 持久化
2. `bencao profile show` 输出当前偏好
3. `bencao profile set --allergy "附子"` 后,提问"附子有什么功效?"的回答末尾有偏好驱动的提醒(由 `generate` 节点追加)
4. `bencao profile clear` 清空偏好
5. 新增测试覆盖:
   - UserProfile round-trip(写入 → 读回 → 修改 → 写回)
   - allergy 在 answer 末尾追加
   - 偏好为空时不追加任何内容
6. README 增加"用户偏好"章节

## 涉及文件
- `src/bencao/user_profile.py`(新增)
- `src/bencao/agent/nodes/generate.py`(注入偏好)
- `src/bencao/cli.py`(新增 `cmd_profile`)
- `tests/test_user_profile.py`(新增)
- `README.md`(新增"用户偏好"章节)

## 不在本期
- 多用户 / 云端同步(本地 JSON 即可,够 demo)
- 自动从对话里抽取偏好(NLP 抽取需要更严谨,放后续)
- 加密存储(本地 demo,假设用户机器可信)
