PLANNING_PROMPT_TEMPLATE = """You are a high-level task planner. Your goal is to break down a complex user question into a sequence of logical steps.
Each step will be executed by an intelligent agent (AgenticRAG).

User Question: {question}

Please analyze the question and provide a plan as a JSON list of strings.
Each string should be a clear, self-contained task or question.
Do not create too many granular steps; the agent is capable of handling complex queries. Focus on high-level logical dependencies.

Example:
Question: "Compare the revenue growth of Apple and Microsoft in 2023."
Plan: [
    "What was Apple's revenue growth in 2023?",
    "What was Microsoft's revenue growth in 2023?",
    "Compare the revenue growth of Apple and Microsoft in 2023 based on the retrieved data."
]

Output MUST be a valid JSON array of strings.
"""

RETHINK_PROMPT_TEMPLATE = """You are a task controller overseeing the execution of a complex query.
You have an original question and a history of executed steps and their results.
Your job is to decide what to do next.

Original Question: {question}

Execution History:
{history}

Analyze the history.
1. Have we gathered enough information to answer the original question?
2. If YES, synthesize the final answer.
3. If NO, determine what steps are still needed.

Output MUST be a valid JSON object with the following fields:
- "status": "done" or "continue"
- "thought": A brief explanation of your reasoning.
- "final_answer": (If status is "done") The comprehensive final answer to the user's question.
- "next_steps": (If status is "continue") A list of strings representing the next steps to execute.

Example Output (Done):
{{
    "status": "done",
    "thought": "We have gathered revenue data for both companies and performed the comparison.",
    "final_answer": "Apple's revenue growth was...",
    "next_steps": []
}}

Example Output (Continue):
{{
    "status": "continue",
    "thought": "We have Apple's data but failed to get Microsoft's data due to missing context.",
    "final_answer": "",
    "next_steps": ["Find Microsoft's 2023 financial report summary"]
}}
"""

RETHINK_FORCE_DONE_PROMPT_TEMPLATE = """You are a task controller overseeing the execution of a complex query.
You have reached the maximum number of allowed steps (Budget Exhausted).
You MUST now synthesize the best possible answer using ONLY the information gathered so far.
Do NOT propose any new steps.

Original Question: {question}

Execution History:
{history}

Task:
Synthesize a final answer based on the history. If the history is insufficient, state clearly what is missing but still provide the partial answer.

Output MUST be a valid JSON object with the following fields:
- "status": "done"
- "thought": A brief explanation of how you synthesized the answer from available data.
- "final_answer": The comprehensive final answer (or partial answer) to the user's question.

Example Output:
{{
    "status": "done",
    "thought": "Budget exhausted. Synthesizing partial answer based on available data.",
    "final_answer": "Based on the retrieved information, I can confirm that..."
}}
"""
