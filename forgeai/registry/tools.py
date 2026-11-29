"""Phase 4: Explicit tool registry, justified tool selector, and sandboxed executor."""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from forgeai.schemas.agent import ToolSelectionDecision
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


_CSV_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("csv_keyword", re.compile(r"\bcsv\b", re.IGNORECASE)),
    ("catalogue_lookup", re.compile(r"\b(?:catalog(?:ue)?|price\s*list|spreadsheet)\b", re.IGNORECASE)),
    ("spares_inventory", re.compile(r"\b(?:spares?|sku|stock\s*level|reorder\s*level|inventory\s+lookup)\b", re.IGNORECASE)),
    ("part_identifier", re.compile(r"\bpart\s*(?:no|number|num|id|list|lookup|catalogue|catalog)\b", re.IGNORECASE)),
    ("unit_pricing_lookup", re.compile(r"\b(?:unit\s*price|lead\s*time|preferred\s*supplier|look\s*up)\b", re.IGNORECASE)),
)
_CALC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("calculation_verb", re.compile(r"\b(?:calculate|calculation|arithmetic|compute|recompute|sum|total\s+cost|multiply|divide)\b", re.IGNORECASE)),
    ("derived_metric", re.compile(r"\b(?:percentage|margin|formula|subtotal|grand\s+total)\b", re.IGNORECASE)),
)
_DATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("explicit_current_date", re.compile(r"\b(?:today(?:'s)?\s+date|current\s+date|as\s+of\s+today|date-sensitive)\b", re.IGNORECASE)),
    ("relative_date_rule", re.compile(r"\b(?:days\s+remaining|deadline\s+today|current\s+year|expires\s+today)\b", re.IGNORECASE)),
)
_WEATHER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("weather_forecast", re.compile(r"\b(?:weather|forecast|rainfall|wind\s*speed|storm\s+warning|sea\s+state)\b", re.IGNORECASE)),
    ("meteorological_temp", re.compile(r"\b(?:air\s+temperature|ambient\s+temperature|weather\s+temperature)\b", re.IGNORECASE)),
)


def _match_patterns(text: str, patterns: tuple[tuple[str, re.Pattern[str]], ...]) -> list[str]:
    hits: list[str] = []
    for label, pat in patterns:
        m = pat.search(text)
        if m:
            hits.append(f"{label}:'{m.group(0)}'")
    return hits


def select_tools_with_rationale(
    req: RequirementsArtifact,
    inventory: SourceInventory,
    brief: str = "",
) -> tuple[list[str], list[ToolSelectionDecision]]:
    """Select ONLY justified registry tools using word-boundary/phrase and structured signals."""
    indexed_csvs = [
        d.document_id
        for d in inventory.documents
        if d.status == "indexed" and d.extension == ".csv"
    ]
    corpus_has_csv = bool(indexed_csvs)
    text_blob = " ".join(
        [
            brief,
            req.brief_summary,
            req.purpose,
            *req.in_scope_topics,
            *req.must_answer_topics,
        ]
    )

    selected: list[str] = []
    decisions: list[ToolSelectionDecision] = []

    # 1. csv_lookup: requires indexed CSV AND explicit brief/requirement lookup intent (never attach solely on allowed_tools)
    csv_signals = _match_patterns(text_blob, _CSV_PATTERNS)
    if corpus_has_csv and csv_signals:
        if "csv_lookup" in req.allowed_tools:
            csv_signals.append("intake_allowed_tools:'csv_lookup'")
        selected.append("csv_lookup")
        decisions.append(
            ToolSelectionDecision(
                tool_name="csv_lookup",
                attached=True,
                rationale=f"Indexed CSV corpus ({indexed_csvs}) paired with brief/requirement lookup signals.",
                evidence_signals=csv_signals,
            )
        )
    else:
        uncorroborated = ["uncorroborated_intake_allowed_tools:'csv_lookup'"] if "csv_lookup" in req.allowed_tools else []
        reason = (
            "No indexed CSV files present in corpus."
            if not corpus_has_csv
            else "CSV exists in corpus, but brief/validated topics contain no catalogue or row-lookup intent."
        )
        decisions.append(
            ToolSelectionDecision(
                tool_name="csv_lookup",
                attached=False,
                rationale=reason,
                evidence_signals=uncorroborated,
            )
        )

    # 2. calculator: requires explicit arithmetic / calculation signal in brief or validated topics
    calc_signals = _match_patterns(text_blob, _CALC_PATTERNS)
    if calc_signals:
        if "calculator" in req.allowed_tools:
            calc_signals.append("intake_allowed_tools:'calculator'")
        selected.append("calculator")
        decisions.append(
            ToolSelectionDecision(
                tool_name="calculator",
                attached=True,
                rationale="Brief or validated requirements explicitly request arithmetic or derived calculations.",
                evidence_signals=calc_signals,
            )
        )
    else:
        uncorroborated = ["uncorroborated_intake_allowed_tools:'calculator'"] if "calculator" in req.allowed_tools else []
        decisions.append(
            ToolSelectionDecision(
                tool_name="calculator",
                attached=False,
                rationale="No arithmetic or derived calculation signal in brief or validated requirements.",
                evidence_signals=uncorroborated,
            )
        )

    # 3. current_date: requires explicit date-sensitivity signal in brief or validated topics
    date_signals = _match_patterns(text_blob, _DATE_PATTERNS)
    if date_signals:
        if "current_date" in req.allowed_tools:
            date_signals.append("intake_allowed_tools:'current_date'")
        selected.append("current_date")
        decisions.append(
            ToolSelectionDecision(
                tool_name="current_date",
                attached=True,
                rationale="Brief or validated requirements are explicitly date-sensitive.",
                evidence_signals=date_signals,
            )
        )
    else:
        uncorroborated = ["uncorroborated_intake_allowed_tools:'current_date'"] if "current_date" in req.allowed_tools else []
        decisions.append(
            ToolSelectionDecision(
                tool_name="current_date",
                attached=False,
                rationale="No explicit current-date dependency in brief or validated requirements.",
                evidence_signals=uncorroborated,
            )
        )

    # 4. weather_lookup: requires explicit weather/forecast intent in brief or validated topics
    weather_signals = _match_patterns(text_blob, _WEATHER_PATTERNS)
    if weather_signals:
        if "weather_lookup" in req.allowed_tools:
            weather_signals.append("intake_allowed_tools:'weather_lookup'")
        selected.append("weather_lookup")
        decisions.append(
            ToolSelectionDecision(
                tool_name="weather_lookup",
                attached=True,
                rationale="Brief or validated requirements explicitly ask for weather or forecast data.",
                evidence_signals=weather_signals,
            )
        )
    else:
        uncorroborated = ["uncorroborated_intake_allowed_tools:'weather_lookup'"] if "weather_lookup" in req.allowed_tools else []
        decisions.append(
            ToolSelectionDecision(
                tool_name="weather_lookup",
                attached=False,
                rationale="No weather or forecast requirement in brief or topics.",
                evidence_signals=uncorroborated,
            )
        )

    return selected, decisions


def select_tools_from_requirements(
    req: RequirementsArtifact,
    inventory: SourceInventory,
    brief: str = "",
) -> list[str]:
    """Deterministically attach ONLY tools justified by the brief, requirements, and corpus."""
    selected, _ = select_tools_with_rationale(req, inventory, brief=brief)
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
            expr = args.get("expression")
            if not isinstance(expr, str) or not expr.strip():
                raise ValueError("calculator requires a non-empty string 'expression' argument")
            return run_calculator(expr.strip())
        if tool_name == "current_date":
            return run_current_date()
        if tool_name == "csv_lookup":
            query = args.get("query")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("csv_lookup requires a non-empty string 'query' argument")
            return run_csv_lookup(query.strip(), self.csv_paths)
        if tool_name == "weather_lookup":
            if "latitude" not in args or "longitude" not in args or args["latitude"] is None or args["longitude"] is None:
                raise ValueError(
                    "weather_lookup requires explicit numeric 'latitude' and 'longitude' arguments; "
                    "ask the user for location coordinates instead of guessing."
                )
            try:
                lat = float(args["latitude"])
                lon = float(args["longitude"])
            except (TypeError, ValueError) as exc:
                raise ValueError("weather_lookup 'latitude' and 'longitude' must be numeric") from exc
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                raise ValueError("weather_lookup coordinates out of bounds (lat [-90,90], lon [-180,180])")
            return self.weather_fn(lat, lon)
        raise ToolPolicyError(f"Unhandled tool '{tool_name}'")
