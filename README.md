# LLM Data Analysis Agent

Upload any CSV dataset and ask questions in plain English. The agent uses Claude's tool-use API to autonomously decide which Pandas operations to run, generate charts, and explain findings — without you writing a line of code.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Anthropic](https://img.shields.io/badge/LLM-Claude_Haiku-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)

---

## What it does

- Uploads any CSV and makes it queryable via natural language
- Agent autonomously decides which tools to call — describe, sample, compute, plot
- Multi-turn conversation with full context memory
- Sandboxed Python execution — no file I/O, no imports, 5s timeout
- Exposes tool call trace in the UI so you can see exactly what the agent did

## Example questions

```
What are the main patterns in this dataset?
Which category generates the most revenue on average?
Show me a bar chart of sales by region
Is there a correlation between units sold and customer rating?
What months have the highest revenue? Plot it as a line chart.
```

---

## Architecture

```
User question (Streamlit)
        │
        ▼
  Agent loop (agent.py)
        │
        ├── Call Claude API with tool schemas
        │
        ├── Claude returns tool_use blocks
        │         │
        │         ▼
        │   dispatch() → describe / run_python / plot_chart / get_sample
        │         │
        │         ▼
        │   sandbox.py (safe exec with allowlist builtins)
        │         │
        │         ▼
        │   Feed results back to Claude
        │
        └── Claude returns end_turn → final answer
```

## Tools available to the agent

| Tool | What it does |
|------|-------------|
| `describe_dataset` | Shape, dtypes, null counts, summary stats |
| `get_sample` | First N rows as a table |
| `run_python` | Execute Pandas code in a sandbox |
| `plot_chart` | Generate bar, line, histogram, or scatter chart |

## Safety

The `run_python` tool executes code in a restricted sandbox:
- Only safe builtins are available (`len`, `sum`, `print`, etc.)
- No `import`, `open`, `eval`, `exec` accessible
- Hard 5-second execution timeout
- Output is capped to prevent runaway responses

---

## Quickstart

```bash
git clone https://github.com/guilherme-simoes/llm-data-agent.git
cd llm-data-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your Anthropic API key
streamlit run app.py
```

A sample dataset (`data/sales_sample.csv`) is included to demo immediately.

## Docker

```bash
docker build -t llm-data-agent .
docker run -p 8501:8501 -e ANTHROPIC_API_KEY=your-key llm-data-agent
```

---

## Design decisions

**Why tool use instead of prompt engineering?** Claude's native tool-use API is more reliable than asking the model to output structured JSON in a prompt. The model knows it has tools; it decides when and how to use them based on the question — no brittle parsing required.

**Why a custom sandbox instead of a full interpreter?** A restricted `exec()` with an allowlisted `__builtins__` dict is sufficient for Pandas operations and avoids the complexity of a separate process or container. The 5-second threading timeout catches infinite loops.

**Why pass full conversation history?** Claude has no memory between API calls. Passing the full `history` list on every turn is the standard pattern — it lets the agent ask clarifying questions and refer back to previous analysis steps in the same session.

---

## Author

Guilherme Simões · [LinkedIn](https://linkedin.com/in/guilherme-simoes) · [guicmls@gmail.com](mailto:guicmls@gmail.com)
