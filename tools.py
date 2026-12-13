from __future__ import annotations

import ast
import math
import operator
from datetime import datetime
from pathlib import Path
from typing import Callable

import wikipedia
from duckduckgo_search import DDGS
from langchain_core.tools import tool

NOTES_DIR = Path(__file__).resolve().parent / "notes"

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MATH_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
}

_MATH_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _MATH_CONSTS:
        return _MATH_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent is too large.")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func = _MATH_FUNCS.get(node.func.id)
        if func is None or node.keywords:
            raise ValueError(f"Unsupported function: {node.func.id}")
        args = [_eval_ast(arg) for arg in node.args]
        return float(func(*args))
    raise ValueError("Unsupported mathematical expression.")


@tool(description="Search the web via DuckDuckGo for up-to-date information, news, or facts.")
def web_search(query: str) -> str:
    cleaned = query.strip()
    if not cleaned:
        return "Search query cannot be empty."
    try:
        results = DDGS().text(keywords=cleaned, max_results=5)
    except Exception as exc:
        return f"Web search failed: {exc}"

    if not results:
        return f"No web results found for: {cleaned}"

    lines = []
    for idx, item in enumerate(results, start=1):
        title = item.get("title", "Untitled")
        href = item.get("href", "")
        body = item.get("body", "")
        lines.append(f"{idx}. {title}\n   URL: {href}\n   {body}")
    return "\n\n".join(lines)


@tool(description="Look up an encyclopedia summary on Wikipedia. Use language='pl' or 'en'.")
def wikipedia_lookup(query: str, language: str = "pl") -> str:
    cleaned = query.strip()
    if not cleaned:
        return "Wikipedia query cannot be empty."

    lang = language.strip().lower() or "pl"
    if lang not in {"pl", "en", "de", "fr", "es", "uk"}:
        lang = "en"

    try:
        wikipedia.set_lang(lang)
        summary = wikipedia.summary(cleaned, sentences=4, auto_suggest=True)
        page = wikipedia.page(cleaned, auto_suggest=True)
        return f"{page.title} ({page.url}):\n{summary}"
    except wikipedia.DisambiguationError as exc:
        options = ", ".join(exc.options[:6])
        return f"Multiple Wikipedia articles match '{cleaned}': {options}"
    except wikipedia.PageError:
        try:
            matches = wikipedia.search(cleaned, results=5)
            if matches:
                return f"Exact article not found. Closest matches: {', '.join(matches)}"
            return f"No Wikipedia articles found for '{cleaned}'."
        except Exception as exc:
            return f"Wikipedia lookup failed: {exc}"
    except Exception as exc:
        return f"Wikipedia lookup failed: {exc}"


@tool(description="Get the current local date, time, and day of the week.")
def get_current_datetime() -> str:
    now = datetime.now().astimezone()
    return now.strftime("%Y-%m-%d %H:%M:%S %Z (%A)")


@tool(description="Evaluate a mathematical expression safely (supports +, -, *, /, **, sqrt, sin, cos, pi, e).")
def calculate(expression: str) -> str:
    cleaned = expression.strip()
    if not cleaned:
        return "Expression cannot be empty."
    try:
        tree = ast.parse(cleaned, mode="eval")
        result = _eval_ast(tree)
        if result.is_integer():
            return str(int(result))
        return f"{result:.10g}"
    except Exception as exc:
        return f"Calculation error: {exc}"


@tool(description="Save text or research notes to a file inside the project's notes/ directory.")
def save_note(filename: str, content: str) -> str:
    safe_name = Path(filename.strip()).name
    if not safe_name or safe_name in {".", ".."}:
        return "Invalid filename."
    if "." not in safe_name:
        safe_name = f"{safe_name}.md"

    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    target = (NOTES_DIR / safe_name).resolve()
    if target.parent != NOTES_DIR.resolve():
        return "Invalid filename path."

    target.write_text(content, encoding="utf-8")
    return f"Saved note to notes/{safe_name}"


def get_default_tools() -> list:
    return [
        web_search,
        wikipedia_lookup,
        get_current_datetime,
        calculate,
        save_note,
    ]
