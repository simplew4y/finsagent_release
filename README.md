# FinSagent

## 🐶 核心组件
### RAG
- `src/core/ChatService.py`
- `src/core/ChatSessionManager.py`
- `src/core/RAGManager.py`
### Agent
- `src/core/AgenticRAG.py`
- `src/prompts/agent_prompt.py`

## 🛠️ 技术栈
* **LangGraph**: 用于构建状态机和多步迭代的 Agent 工作流。

## 💡 工作流节点及其职责

| 节点名称 | 对应的函数 | 职责描述 | LLM 调用次数 |
| :--- | :--- | :--- | :--- |
| `planning` | `planning_node` | **问题分解与初始化。** 决定是否需要 RAG，并将用户原始问题拆解为具体的**子问题**（`sub_queries`）。设置迭代次数。 | 1 次 |
| `retrieval` | `retrieval_node` | **对子问题执行 RAG 检索。** 根据初始子问题或验证阶段识别的**缺失信息**（`missing_info`）进行检索，获取对应的上下文（`sub_query_contexts`）。 | 看 RAG 需要几次 |
| `tool_execution` | `tool_execution_node` | **工具调用（TODO）。** 执行如市场数据查询等工具，获取实时数据或额外信息（`tool_results`）。 | NA |
| `synthesis` | `synthesis_node` | **答案生成与整合。** 先为每个子问题生成答案（`sub_answers`），再基于所有结果和工具信息**合成**最终答案（`final_answer`）。 | N+1 次 (N 个 sub-query 每个一次 + 最终答案生成一次) |
| `validation` | `validation_node` | **答案质量评估。** 检查最终答案是否完整回答了原始问题。如果不完整，识别出具体的**缺失信息**（`missing_info`）以供下一轮检索。 | 1 次 |

### Note
- `synthesis` 阶段最早实现为基于所有 sub-query 的 chunk 生成最终答案，发现这样做会丢失一些细节，所以决定先生成 sub-answer、保证每个 sub-query 都被精确回答，再基于 sub-answer 生成最终答案。

## 🧠 Agent 状态记忆存储

Agent 在 `AgentState` 中存储和传递信息，包括（目前记忆的实现只支持单轮问答）：

* **`original_query`**: 用户的原始提问。
* **`sub_queries`**: Planning 阶段分解出的子问题列表。
* **`sub_query_contexts`**: 每个子问题对应的 RAG 检索结果（上下文）。
* **`sub_answers`**: 每一轮检索和合成后累积的、每个子问题对应的答案。
* **`final_answer`**: 当前迭代生成的最终回答。
* **`missing_info`**: Validation 节点识别出的、需要进一步检索以补充答案的缺失信息列表。
* **`iteration`**: 当前的循环迭代次数。

## 🔞 Agent State Diagram
![123123](./media/finsagent-state-diagram.png)