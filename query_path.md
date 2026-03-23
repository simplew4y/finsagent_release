# 查询链路文档：用户 Query → 最终回答

## 总览

```
用户 Query
    │
    ▼
[planning]       问题分解 + 判断是否需要 RAG
    │
    ├─ 需要 RAG ──► [retrieval]     四路检索 + Reranker 重排序
    │                   │
    │              fact_check?
    │              失败 ──► [fact_confirmation] → END
    │              通过 ──► [tool_execution]
    │
    └─ 不需要 RAG ─► [tool_execution]  工具调用（股价、IPO 等）
                        │
                        ▼
                    [synthesis]      并行生成子答案 → 合并最终答案
                        │
                        ▼
                    [validation]     验证答案完整性
                        │
                    完整 ──► END
                    不完整 ──► [retrieval]（补充检索，循环直到完整或达到最大迭代次数）
```

---

## Node 1：planning

**职责：** 将用户原始问题分解为子问题，判断是否需要检索，提取时间基准。

**输入：**
- `original_query`：用户原始问题
- `chat_history`：历史对话（格式化为字符串）
- `mode`：`"quick"` 或 `"planning"`

**LLM 调用（同步）：**

根据 `mode` 选择不同 prompt：

- **quick 模式**（`IF_QUERY_RAG_PROMPT_TEMPLATE`）：
  要求 LLM 输出严格 4 行：
  1. 子问题列表（JSON 数组，英文）；若问题含事实陈述，末尾追加 `"FACT_CHECK: ..."` 子问题
  2. 时间基准（`YYYY-MM-DD`）
  3. 是否需要检索数据库（`YES` / `NO`）
  4. 事实核查标识（JSON：`{"has_fact_check": bool, "fact_statement": "..."}`）

- **planning 模式**（`PLANNING_MODE_DECOMPOSE_PROMPT_TEMPLATE`）：
  要求多角度分析（估值、监管、战略、可行性），输出 3 行（无事实核查行）

参数：`temperature=0, top_p=0.8`

**输出（写入 state）：**
- `sub_queries`：子问题列表（已去除 FACT_CHECK 条目）
- `query_time`：时间基准字符串
- `need_rag`：bool
- `has_fact_check`：bool
- `fact_check_query`：事实核查子问题（如有）
- `fact_statement`：待核查的事实陈述

---

## 条件边：should_retrieve

```
need_rag == True  →  retrieval
need_rag == False →  tool_execution
```

---

## Node 2：retrieval

**职责：** 对每个子问题并行检索，返回格式化的上下文字符串。

**输入：**
- `sub_queries`（首次）或 `missing_info`（补充检索时）
- `query_time`：用于 Reranker 时间加权
- `has_fact_check` / `fact_check_query`：控制是否先做事实核查检索

**执行流程：**

若存在事实核查子问题，先单独检索事实核查 query，再并行检索所有普通子问题（`asyncio.gather`）。

**每个子问题的检索调用 `RAG.retrieve(query, query_time)`：**

### 2-1. 四路检索（`EnsembleRetriever.invoke`）

四路结果按 `doc_id` 全局去重合并：

| 路 | 检索器 | 策略 |
|---|---|---|
| 1 | FAISS（主文本） | 向量相似度，先取 2048 候选再筛 top-k；score > 0.72 时扩展 prev/next 相邻 chunk（最多 4 个） |
| 2 | FAISS（标题摘要） | 先检索 title_summary 索引，再从主 chroma 取该标题下所有 chunk |
| 3 | BM25 | 关键词稀疏检索，取 top-k |
| 4 | FAISS（表格） | 检索表格摘要索引，返回对应 HTML content |

所有命中按 `bundle_id` 整组取回（同一段落的相邻 chunk 一起返回）。

### 2-2. Reranker 重排序（`RAG._rank_chunks`）

1. **Reranker 打分**：构造 `[query, chunk_content]` pair 列表，调用 `reranker.compute_score()`（Jina Reranker API），得到每个 chunk 的相关性分数
2. **时间衰减**：`score = max(0, 1 - |query_time - date_published|天数 / 365)`，越接近 query_time 分数越高
3. **最终得分**：`final_score = reranker_score + time_score`
4. **余弦去重**：计算所有 chunk 的 embedding 两两余弦相似度，相似度 > 0.9 的只保留排名更高的那个
5. **贪心选取**：按 final_score 降序遍历，逐步选择 bundle，直到达到 `top_k` 上限（默认 5）
6. **还原顺序**：按 `global_id` 升序排列，恢复文档阅读顺序

### 2-3. 格式化输出（`RAG._format_context`）

每个 chunk 格式化为：
```
Date Published: YYYY-MM-DD; Chunk Source: <doc_id>; Chunk Content: <text>
```
多个 chunk 之间用 `----...----` 分隔线连接，整体作为 `rag_context` 字符串。

**写入 state：**
- `sub_query_contexts`：`{query: rag_context}` 字典

**事实核查（可选，仅 quick 模式且 has_fact_check=True）：**

事实核查 query 的检索结果拿到后，立即触发一次 LLM 调用（async，JSON mode）：

> 请验证用户问题中的事实陈述是否正确。给定：原始问题、待核查陈述、检索到的相关内容。
> 返回 JSON：`{"is_correct": bool, "confidence": "high/medium/low", "explanation": "...", "correct_fact": "..."}`

如果 `is_correct=false` 且 `confidence` 为 high/medium，取消所有普通子问题检索，路由到 fact_confirmation。

---

## 条件边：check_fact_validation

```
fact_check_passed == False  →  fact_confirmation
fact_check_passed == True   →  tool_execution
```

---

## Node 2b：fact_confirmation（仅在事实核查失败时）

**职责：** 直接生成事实纠正回答，不调用 LLM。

根据 `original_query` 中是否含中文字符，以中文或英文输出格式化的纠错说明，包含：原始问题、被标记的陈述、检测到的问题、正确信息。

**输出：** `final_answer`（纠错消息），`is_complete=True` → END

---

## Node 3：tool_execution

**职责：** 让 LLM 决定是否调用实时工具（股价、IPO 信息等），并执行工具调用。

**LLM 调用（async，tool calling）：**

```
[system]  SYS_PROMPT_TEMPLATE（当前时间，Zeekr 品牌顾问角色）
[history] chat_history（最近 10 条）
[user]    original_query
```

LLM 可选择调用：
- `get_stock_price`：查询实时股价
- `get_ipo_info`：查询 IPO 信息

参数：`tools=tools_schema, tool_choice="auto"`

如有工具调用，执行对应 Python 函数，结果存入 `tool_results`。

**输出：** `tool_results`：`{函数名: 返回结果}` 字典

---

## Node 4：synthesis

**职责：** 并行生成各子问题的回答，再合并为最终答案。

**语言检测：** 根据 `original_query` 中是否含 CJK 字符，选择 `lang='中文'` 或 `'English'`。

### 阶段一：子问题并行回答（`asyncio.gather`）

对 `sub_query_contexts` 中每个 `(query, context)` 并发发起 LLM 调用（async）：

消息结构：
```
[system]  SYS_PROMPT_TEMPLATE
[user]    QA_TEMPLATE_WITH_CONTEXT（有检索结果）
          或 QA_TEMPLATE_WITHOUT_CONTEXT（无检索结果）
```

`QA_TEMPLATE_WITH_CONTEXT` 核心约束：
- 只使用 Retrieved Context 中的内容回答
- 有时间冲突时优先使用较新文档
- 报告当前数值，不累加历史数值
- 负面信息后跟随正面信息

`QA_TEMPLATE_WITHOUT_CONTEXT`：用通用知识回答；若涉及 Zeekr 品牌相关无法确定的问题，提示转人工。

参数：`temperature=0`

结果写入 `sub_answers`（与历次迭代的答案合并）。

### 阶段二：最终合并（同步）

整合所有子答案（含历史迭代），若有工具调用结果则前置拼入，然后同步调用 LLM：

```
[user]  FINAL_SYNTHESIS_PROMPT_TEMPLATE
        包含：original_query、所有 sub_answers 拼接、lang
```

核心约束：只使用子答案中的事实，不添加额外信息；不用 markdown 或列表；自然对话语气。

参数：`temperature=0, max_tokens=512`

**输出：** `final_answer`

---

## Node 5：validation

**职责：** 验证最终答案是否完整覆盖了所有子问题，识别缺失信息。

**LLM 调用（同步，JSON mode）：**

```
[user]  VALIDATION_PROMPT_TEMPLATE
        包含：original_query、sub_queries 列表、final_answer
```

LLM 返回 JSON：
```json
{
  "完整性": "是/否",
  "原因": "简短说明",
  "缺失信息": ["具体可检索的查询1", "查询2", ...]
}
```

参数：`temperature=0, max_tokens=512, response_format={"type":"json_object"}`

**输出：**
- `is_complete`：bool
- `missing_info`：缺失信息查询列表
- `iteration`：当前迭代次数 + 1

---

## 条件边：should_continue

```
is_complete == True          →  END
iteration >= max_iterations  →  END
否则                          →  retrieval（用 missing_info 作为新的检索查询）
```

`max_iterations`：quick 模式默认 2，planning 模式默认 1。

---

## LLM 调用汇总

| 节点 | Prompt 模板 | 同步/异步 | 特殊参数 |
|---|---|---|---|
| planning | `IF_QUERY_RAG_PROMPT_TEMPLATE`（quick）/ `PLANNING_MODE_DECOMPOSE_PROMPT_TEMPLATE`（planning） | 同步 | `temperature=0, top_p=0.8` |
| retrieval（事实核查） | 内联 prompt | 异步 | `temperature=0, response_format=json_object` |
| tool_execution | `SYS_PROMPT_TEMPLATE` + 历史 | 异步 | `tools=tools_schema, tool_choice=auto` |
| synthesis（子答案） | `SYS_PROMPT_TEMPLATE` + `QA_TEMPLATE_WITH/WITHOUT_CONTEXT` | 异步（并发） | `temperature=0` |
| synthesis（最终合并） | `FINAL_SYNTHESIS_PROMPT_TEMPLATE` | 同步 | `temperature=0, max_tokens=512` |
| validation | `VALIDATION_PROMPT_TEMPLATE` | 同步 | `temperature=0, max_tokens=512, response_format=json_object` |
