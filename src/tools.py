"""
tools.py
Defines the four tools available to the agent:
  - describe_dataset
  - get_sample
  - run_python
  - plot_chart

Each tool has:
  - An Anthropic tool schema (passed to the API)
  - A Python implementation that operates on a DataFrame
"""
from __future__ import annotations

import io
import json

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import pandas as pd

from src.config import MAX_ROWS_DISPLAY
from src.sandbox import execute

# ── Tool schemas (sent to the Anthropic API) ─────────────────────────────────

TOOL_SCHEMAS = [
    {
        "name": "describe_dataset",
        "description": (
            "Returns an overview of the dataset: shape, column names, data types, "
            "null counts, and summary statistics for numeric columns. "
            "Call this first before any analysis."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "get_sample",
        "description": "Returns the first N rows of the dataset as a formatted table.",
        "input_schema": {
            "type": "object",
            "properties": {
                "n": {
                    "type": "integer",
                    "description": f"Number of rows to return (max {MAX_ROWS_DISPLAY})",
                    "default": 5,
                }
            },
            "required": [],
        },
    },
    {
        "name": "run_python",
        "description": (
            "Executes a Python/Pandas expression on the dataset. "
            "The DataFrame is available as `df`. "
            "Use print() to display results. "
            "Do NOT use import statements or file I/O. "
            "Examples: 'print(df[\"column\"].value_counts())', "
            "'print(df.groupby(\"category\")[\"value\"].mean())'"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute. Keep it concise and safe.",
                }
            },
            "required": ["code"],
        },
    },
    {
        "name": "plot_chart",
        "description": (
            "Generates a chart from the dataset. "
            "Returns a base64-encoded PNG image."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "chart_type": {
                    "type": "string",
                    "enum": ["bar", "line", "histogram", "scatter"],
                    "description": "Type of chart to generate",
                },
                "x_col": {
                    "type": "string",
                    "description": "Column name for x-axis (or values for histogram)",
                },
                "y_col": {
                    "type": "string",
                    "description": "Column name for y-axis (not required for histogram)",
                },
                "title": {
                    "type": "string",
                    "description": "Chart title",
                },
                "top_n": {
                    "type": "integer",
                    "description": "For bar charts: show only the top N values",
                    "default": 15,
                },
            },
            "required": ["chart_type", "x_col"],
        },
    },
]


# ── Tool implementations ──────────────────────────────────────────────────────

def describe_dataset(df: pd.DataFrame) -> str:
    rows, cols = df.shape
    dtypes = df.dtypes.astype(str).to_dict()
    nulls = df.isnull().sum().to_dict()
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    summary = {
        "shape": {"rows": rows, "columns": cols},
        "columns": list(df.columns),
        "dtypes": dtypes,
        "null_counts": {k: v for k, v in nulls.items() if v > 0},
        "numeric_summary": {},
    }

    if numeric_cols:
        stats = df[numeric_cols].describe().round(3)
        summary["numeric_summary"] = stats.to_dict()

    return json.dumps(summary, indent=2)


def get_sample(df: pd.DataFrame, n: int = 5) -> str:
    n = min(n, MAX_ROWS_DISPLAY)
    return df.head(n).to_string(index=False)


def run_python(df: pd.DataFrame, code: str) -> str:
    return execute(code, df)


def plot_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: str,
    y_col: str | None = None,
    title: str = "",
    top_n: int = 15,
) -> tuple[str, bytes]:
    """
    Returns (description_str, png_bytes).
    """
    if x_col not in df.columns:
        return f"Error: column '{x_col}' not found in dataset.", b""
    if y_col and y_col not in df.columns:
        return f"Error: column '{y_col}' not found in dataset.", b""

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.spines[["top", "right"]].set_visible(False)

    try:
        if chart_type == "histogram":
            ax.hist(df[x_col].dropna(), bins=30, color="#378ADD", edgecolor="white")
            ax.set_xlabel(x_col)
            ax.set_ylabel("Count")

        elif chart_type == "bar":
            counts = df[x_col].value_counts().head(top_n)
            ax.bar(counts.index.astype(str), counts.values, color="#378ADD")
            ax.set_xlabel(x_col)
            ax.set_ylabel("Count")
            plt.xticks(rotation=45, ha="right")

        elif chart_type == "line":
            if y_col:
                ax.plot(df[x_col], df[y_col], color="#378ADD", linewidth=1.5)
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
            else:
                return "Error: line chart requires y_col.", b""

        elif chart_type == "scatter":
            if y_col:
                ax.scatter(df[x_col], df[y_col], color="#378ADD", alpha=0.5, s=20)
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
            else:
                return "Error: scatter chart requires y_col.", b""

        ax.set_title(title or f"{chart_type.capitalize()}: {x_col}")
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        buf.seek(0)
        png_bytes = buf.read()
        plt.close(fig)

        return f"Chart generated: {title or x_col}", png_bytes

    except Exception as e:
        plt.close(fig)
        return f"Error generating chart: {e}", b""


# ── Dispatcher ────────────────────────────────────────────────────────────────

def dispatch(
    tool_name: str,
    tool_input: dict,
    df: pd.DataFrame,
) -> tuple[str, bytes | None]:
    """
    Route a tool call to its implementation.
    Returns (text_result, optional_image_bytes).
    """
    if tool_name == "describe_dataset":
        return describe_dataset(df), None

    elif tool_name == "get_sample":
        return get_sample(df, n=tool_input.get("n", 5)), None

    elif tool_name == "run_python":
        code = tool_input.get("code", "")
        return run_python(df, code), None

    elif tool_name == "plot_chart":
        text, img = plot_chart(
            df,
            chart_type=tool_input["chart_type"],
            x_col=tool_input["x_col"],
            y_col=tool_input.get("y_col"),
            title=tool_input.get("title", ""),
            top_n=tool_input.get("top_n", 15),
        )
        return text, img if img else None

    else:
        return f"Error: unknown tool '{tool_name}'", None
