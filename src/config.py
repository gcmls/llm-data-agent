import os
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY: str = os.environ["ANTHROPIC_API_KEY"]

# Agent
LLM_MODEL: str = "claude-haiku-4-5-20251001"
MAX_TOKENS: int = 2048
MAX_TOOL_ROUNDS: int = 8       # max consecutive tool calls before forcing a final answer
MAX_ROWS_DISPLAY: int = 20     # max rows returned by get_sample / run_python

SYSTEM_PROMPT = """You are a data analysis assistant. The user has uploaded a dataset \
and wants to understand it through natural language questions.

You have access to the following tools:
- describe_dataset: get shape, column types, null counts, and summary statistics
- get_sample: retrieve the first N rows
- run_python: execute a Pandas expression on the dataset (the DataFrame is called `df`)
- plot_chart: generate a bar, line, histogram, or scatter chart

Rules:
1. Always call describe_dataset first if you haven't seen the dataset yet.
2. If a question is ambiguous, ask ONE clarifying question before running code.
3. When running Python, keep expressions concise and safe — no file I/O, no imports.
4. Always explain your findings in plain English after showing results.
5. If a calculation returns an unexpected result, reason about why before concluding.
"""
