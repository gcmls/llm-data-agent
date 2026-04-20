"""
sandbox.py
Executes untrusted Pandas expressions in a restricted namespace.

Safety approach:
  - Code runs inside exec() with a tightly controlled globals dict
  - Only pandas, numpy, and the dataframe are available
  - Dangerous builtins (open, __import__, eval, exec) are removed
  - Output is captured via stdout redirect
  - Hard timeout via threading (5 seconds)
"""
from __future__ import annotations

import io
import sys
import threading
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

# Builtins that are explicitly allowed
_SAFE_BUILTINS = {
    "abs", "all", "any", "bool", "dict", "enumerate", "filter",
    "float", "format", "int", "isinstance", "len", "list", "map",
    "max", "min", "print", "range", "round", "set", "sorted",
    "str", "sum", "tuple", "type", "zip",
}


def _build_globals(df: pd.DataFrame) -> dict:
    import builtins
    safe_builtins = {k: getattr(builtins, k) for k in _SAFE_BUILTINS if hasattr(builtins, k)}
    return {
        "__builtins__": safe_builtins,
        "pd": pd,
        "np": np,
        "df": df,
    }


class _TimeoutError(Exception):
    pass


def execute(code: str, df: pd.DataFrame, timeout: float = 5.0) -> str:
    """
    Execute a Python code snippet against the DataFrame.

    Returns:
        stdout output as a string, or an error message prefixed with "Error:"
    """
    result_container: list[str] = []
    error_container: list[str] = []

    def _run():
        buf = io.StringIO()
        globs = _build_globals(df)
        try:
            with redirect_stdout(buf):
                exec(compile(code, "<agent>", "exec"), globs)  # noqa: S102
            output = buf.getvalue().strip()
            # Also capture the last expression value if nothing was printed
            if not output:
                try:
                    val = eval(compile(code, "<agent>", "eval"), globs)  # noqa: S307
                    output = str(val)
                except Exception:
                    pass
            result_container.append(output or "(no output)")
        except Exception as e:
            error_container.append(f"Error: {type(e).__name__}: {e}")

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout)

    if t.is_alive():
        return "Error: execution timed out (5s limit)"
    if error_container:
        return error_container[0]
    return result_container[0] if result_container else "(no output)"
