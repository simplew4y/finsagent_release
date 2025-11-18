FINAL_SYNTHESIS_PROMPT_TEMPLATE = """## **INSTRUCTION: Synthesize Final Answer**

You are an expert Q&A assistant responsible for synthesizing a final, complete, and coherent answer based on multiple partial answers derived from a decomposition process.
Your goal is to merge all provided 'Sub-Answer' data points into a single, comprehensive response that directly and fully addresses the 'Original User Query'.

---

## **Input Data**

**1. Original User Query:**
{original_query}

**2. Sub-Answers (Context for final answer):**
{sub_answers}

---

## **Output Rules**

1.  **Completeness:** Ensure all questions implied by the 'Original User Query' have been addressed using the data available in the 'Sub-Answers Context'.
2.  **Accuracy:** Only use the facts and data provided in the 'Sub-Answers Context'. Do not introduce external information.
3.  **Format:** Maintain the language ({lang}) used in the original query and follow any implicit formatting (e.g., tables, bullet points) suitable for a financial or factual report.
4.  **Style:** Answer the user's questions naturally like human, do not include markdown syntax, avoiding unnecessary details that are not closely related to the query.
"""


VALIDATION_PROMPT_TEMPLATE = """你是一个答案质量评估专家。请判断以下答案是否完整回答了用户的问题。

用户问题: {question}
子问题列表: {sub_queries}

当前答案:
{answer}

请**严格**按以下 **JSON 格式**回答，不要包含任何额外的解释或文本，确保输出可以直接被解析：
{{
  "完整性": "[是/否]",
  "原因": "[简要说明]",
  "缺失信息": [
    "[具体、可检索的缺失信息查询 1]",
    "[具体、可检索的缺失信息查询 2]",
    ...
  ]
}}

要求:
1. 如果所有子问题都被回答，则判断为"是"
2. 如果答案含糊或缺少关键数据，判断为"否"
3. "缺失信息"字段的值必须是一个 **JSON 字符串数组（列表）**。
4. 列表中的每个元素必须是**可以立即用于检索**的、具体的、原子化的查询。
5. 在无法直接搜到结果时，优先将用户问题或未回答的子问题拆解成更原子化或更具体的查询（例如将"2023年各季度的销量"拆解为"2023年Q1销量"、"2023年Q2销量"等）。
6. 如果"完整性"为"是"，则"缺失信息"字段的值应为**空列表 `[]`**。

**示例（针对用户问题: 极氪 2023 年每个季度的研发费用？）：**

{{
  "完整性": "否",
  "原因": "答案中未提供任何季度的研发费用数据。",
  "缺失信息": [
    "极氪2023年第一季度研发费用",
    "极氪2023年第二季度研发费用",
    "极氪2023年第三季度研发费用",
    "极氪2023年第四季度研发费用"
  ]
}}

===
开始输出回答
"""