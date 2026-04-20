"""
agent.py
The agent loop: sends messages to Claude, handles tool calls,
feeds results back, repeats until Claude produces a final text answer.

Conversation history is maintained externally (in Streamlit session state)
and passed in on every call — Claude has no memory between turns otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import anthropic
import pandas as pd

from src.config import (
    ANTHROPIC_API_KEY,
    LLM_MODEL,
    MAX_TOKENS,
    MAX_TOOL_ROUNDS,
    SYSTEM_PROMPT,
)
from src.tools import TOOL_SCHEMAS, dispatch


@dataclass
class AgentTurn:
    """Everything that happened during one user→agent turn."""
    answer: str
    tool_calls: list[dict] = field(default_factory=list)   # [{name, input, result}]
    charts: list[bytes] = field(default_factory=list)       # PNG bytes for each chart


def run_turn(
    user_message: str,
    df: pd.DataFrame,
    history: list[dict],
) -> AgentTurn:
    """
    Run one full agent turn:
      1. Append the user message to history
      2. Call Claude with tool schemas
      3. If Claude calls tools: dispatch, append results, repeat
      4. Return final answer + metadata

    Args:
        user_message: the user's question
        df:           the uploaded DataFrame
        history:      the full conversation history (mutated in-place)

    Returns:
        AgentTurn with the final answer, tool call log, and any chart images
    """
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    history.append({"role": "user", "content": user_message})

    tool_call_log: list[dict] = []
    charts: list[bytes] = []

    for _ in range(MAX_TOOL_ROUNDS):
        response = client.messages.create(
            model=LLM_MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=history,
        )

        # Collect all content blocks from this response
        assistant_content = response.content

        # Check stop reason
        if response.stop_reason == "end_turn":
            # Extract final text answer
            answer = "\n".join(
                block.text for block in assistant_content
                if hasattr(block, "text")
            )
            history.append({"role": "assistant", "content": assistant_content})
            return AgentTurn(answer=answer, tool_calls=tool_call_log, charts=charts)

        if response.stop_reason == "tool_use":
            # Append assistant message with tool use blocks
            history.append({"role": "assistant", "content": assistant_content})

            # Process each tool call
            tool_results = []
            for block in assistant_content:
                if block.type != "tool_use":
                    continue

                tool_name = block.name
                tool_input = block.input

                text_result, img_bytes = dispatch(tool_name, tool_input, df)

                if img_bytes:
                    charts.append(img_bytes)

                tool_call_log.append({
                    "name": tool_name,
                    "input": tool_input,
                    "result": text_result[:500],  # truncate for display
                })

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": text_result,
                })

            # Feed all results back in one user turn
            history.append({"role": "user", "content": tool_results})

        else:
            # Unexpected stop reason — bail out
            break

    # Fallback if we hit MAX_TOOL_ROUNDS
    return AgentTurn(
        answer="I reached the maximum number of analysis steps. Please try a more specific question.",
        tool_calls=tool_call_log,
        charts=charts,
    )
