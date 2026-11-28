"""Phase 4: Explicit tool registry, justified tool selector, and sandboxed executor."""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from forgeai.schemas.documents import SourceInventory
from forgeai.schemas.requirements import RequirementsArtifact

SUPPORTED_TOOL_NAMES = ("csv_lookup", "calculator", "current_date", "weather_lookup")

_SAFE_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class ToolPolicyError(PermissionError):
    """Raised when an agent attempts to invoke an unattached or unknown tool."""


@dataclass(frozen=True)
class ToolSpec:
    """Declarative specification of a registry tool."""

    name: str
    description: str
    args_schema: str
    attach_rule: str


TOOL_CATALOG: dict[str, ToolSpec] = {
    "csv_lookup": ToolSpec(
        name="csv_lookup",
        description="Search and filter rows in supplied CSV catalogues.",
        args_schema='{"query": "<part number, name, or keyword>"}',
        attach_rule="Attach only when task needs a supplied CSV/catalogue lookup.",
    ),
    "calculator": ToolSpec(
        name="calculator",
        description="Evaluate safe arithmetic expressions and derived totals.",
        args_schema='{"expression": "<arithmetic expression e.g. 14 * 85.5>"}',
        attach_rule="Attach only when task requires arithmetic or derived calculation.",
    ),
    "current_date": ToolSpec(
        name="current_date",
        description="Return current UTC date for date-sensitive rules.",
        args_schema="{}",
        attach_rule="Attach only when task is explicitly date-sensitive.",
    ),
    "weather_lookup": ToolSpec(
        name="weather_lookup",
        description="Fetch current weather/forecast via Open-Meteo API.",
        args_schema='{"latitude": 51.92, "longitude": 4.48}',
        attach_rule="Attach only when brief explicitly requires weather/forecast data.",
    ),
}


def select_tools_from_requirements(
    req: RequirementsArtifact,
    inventory: SourceInventory,
    brief: str = "",
) -> list[str]:
    """Deterministically attach ONLY tools justified by the brief, requirements, and corpus."""
    corpus_has_csv = any(
        d.status == "indexed" and d.extension == ".csv" for d in inventory.documents
    )
    text_blob = " ".join(
        [
            brief,
            req.brief_summary,
            req.purpose,
            *req.in_scope_topics,
            *req.must_answer_topics,
        ]
    ).lower()

    selected: list[str] = []

    # 1. csv_lookup: only when CSV exists AND task needs catalogue/table/part/inventory/csv lookup
    csv_cues = ("csv", "catalogue", "catalog", "spares", "part", "sku", "stock", "price", "supplier", "inventory", "lookup")
    if corpus_has_csv and (any(cue in text_blob for cue in csv_cues) or "csv_lookup" in req.allowed_tools):
        selected.append("csv_lookup")

    # 2. calculator: only when arithmetic/derived calculation is requested
    calc_cues = ("calculate", "calculation", "arithmetic", "compute", "total cost", "sum", "multiply", "percentage", "margin", "formula")
    if any(cue in text_blob for cue in calc_cues):
        selected.append("calculator")

    # 3. current_date: only when explicitly date-sensitive
    date_cues = ("today", "current date", "as of today", "date-sensitive", "deadline today", "days remaining", "current year")
    if any(cue in text_blob for cue in date_cues):
        selected.append("current_date")

    # 4. weather_lookup: only when brief explicitly asks for weather/forecast
    weather_cues = ("weather", "forecast", "temperature", "wind speed", "storm", "rainfall")
    if any(cue in text_blob for cue in weather_cues):
        selected.append("weather_lookup")

    return selected


def _eval_math_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        return float(_SAFE_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return float(_SAFE_UNARY_OPS[type(node.op)](_eval_math_node(node.operand)))
    raise ValueError(f"Unsupported arithmetic expression element: {type(node).__name__}")


def run_calculator(expression: str) -> dict[str, Any]:
    """Safely evaluate arithmetic expression without eval()."""
    tree = ast.parse(expression.strip(), mode="eval")
    result = _eval_math_node(tree)
    return {"expression": expression, "result": round(result, 6)}


def run_current_date() -> dict[str, str]:
    """Return current UTC date and ISO timestamp."""
    now = datetime.now(UTC)
    return {"utc_date": now.date().isoformat(), "utc_iso": now.isoformat()}


def run_csv_lookup(
    query: str,
    csv_paths: list[Path],
    limit: int = 10,
) -> dict[str, Any]:
    """Search indexed CSV files for rows matching query terms."""
    terms = [t for t in query.lower().split() if t]
    matches: list[dict[str, Any]] = []
    for path in csv_paths:
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        for idx, row in df.iterrows():
            row_dict = {str(k): str(v) for k, v in row.to_dict().items()}
            haystack = " ".join(f"{k} {v}" for k, v in row_dict.items()).lower()
            if not terms or any(t in haystack for t in terms):
                row_num = int(idx) + 1 if isinstance(idx, int) else 0
                matches.append({"file": path.name, "row": row_num, "data": row_dict})
                if len(matches) >= limit:
                    return {"query": query, "matches": matches}
    return {"query": query, "matches": matches}


def run_weather_lookup(latitude: float, longitude: float) -> dict[str, Any]:
    """Query free keyless Open-Meteo forecast API."""
    url = "https://api.open-meteo.com/v1/forecast"
    params: dict[str, str | float] = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,wind_speed_10m",
    }
    with httpx.Client(timeout=10.0) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()
    return {
        "latitude": latitude,
        "longitude": longitude,
        "current": data.get("current", {}),
    }


class ToolExecutor:
    """Executes ONLY tools explicitly enabled in an AgentDefinition."""

    def __init__(
        self,
        enabled_tools: list[str],
        csv_paths: list[Path] | None = None,
        weather_fn: Callable[[float, float], dict[str, Any]] | None = None,
    ) -> None:
        self.enabled_tools = set(enabled_tools)
        self.csv_paths = csv_paths or []
        self.weather_fn = weather_fn or run_weather_lookup

    def execute(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Run tool_name if enabled; otherwise raise ToolPolicyError."""
        if tool_name not in TOOL_CATALOG:
            raise ToolPolicyError(f"Unknown tool '{tool_name}'")
        if tool_name not in self.enabled_tools:
            raise ToolPolicyError(
                f"Tool '{tool_name}' is not enabled for this agent (enabled={sorted(self.enabled_tools)})"
            )

        if tool_name == "calculator":
            return run_calculator(str(args.get("expression", "")))
        if tool_name == "current_date":
            return run_current_date()
        if tool_name == "csv_lookup":
            return run_csv_lookup(str(args.get("query", "")), self.csv_paths)
        if tool_name == "weather_lookup":
            return self.weather_fn(float(args.get("latitude", 0.0)), float(args.get("longitude", 0.0)))
        raise ToolPolicyError(f"Unhandled tool '{tool_name}'")
