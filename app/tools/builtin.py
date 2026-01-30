from app.schemas.tools import ToolSpec
from app.tools.registry import ToolRegistry


def register_builtin_tools(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="now",
            description="Get the current time. Optional timezone arg supports 'UTC' (default UTC).",
            parameters={
                "type": "object",
                "properties": {
                    "timezone": {"type": "string", "description": "Timezone name, e.g. 'UTC'."}
                },
                "required": []
            },
        ),
        fn=_now_tool,
    )

    registry.register(
        ToolSpec(
            name="calc",
            description="Do a simple arithmetic calculation safely (supports + - * / and parentheses).",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression, e.g. '12*(3+4)'"}
                },
                "required": ["expression"]
            },
        ),
        fn=_calc_tool,
    )


def _now_tool(args: dict):
    from datetime import datetime, timezone

    tz = (args or {}).get("timezone", "UTC")
    # For now we only support UTC in a safe deterministic way
    if tz and str(tz).upper() != "UTC":
        raise ValueError("Only timezone='UTC' is supported right now")

    return {"utc": datetime.now(timezone.utc).isoformat()}


def _calc_tool(args: dict):
    expr = args.get("expression", "")
    if not isinstance(expr, str) or len(expr) > 200:
        raise ValueError("expression must be a short string")

    allowed = set("0123456789+-*/(). %")
    if any(ch not in allowed for ch in expr):
        raise ValueError("expression contains invalid characters")

    return {"result": eval(expr, {"__builtins__": {}}, {})}
