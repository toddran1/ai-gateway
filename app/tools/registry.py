from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Dict, List
import asyncio

from app.schemas.tools import ToolSpec, ToolCall, ToolResult
from app.core.errors import AppError

class ToolExecutionError(AppError):
    def __init__(self, message="Tool execution failed"):
        super().__init__(code="TOOL_EXECUTION_FAILED", message=message, status_code=500, retryable=False)

@dataclass(frozen=True)
class RegisteredTool:
    spec: ToolSpec
    fn: Callable[[Dict[str, Any]], Any]  # sync or async wrapper handled

class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, RegisteredTool] = {}

    def register(self, tool: ToolSpec, fn: Callable[[Dict[str, Any]], Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = RegisteredTool(spec=tool, fn=fn)

    def list_specs(self) -> List[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def get(self, name: str) -> RegisteredTool:
        if name not in self._tools:
            raise ToolExecutionError(f"Unknown tool: {name}")
        return self._tools[name]

    async def execute(self, call: ToolCall, timeout_s: float = 5.0) -> ToolResult:
        tool = self.get(call.name)

        async def run():
            res = tool.fn(call.arguments)
            if asyncio.iscoroutine(res):
                res = await res
            return res

        try:
            output = await asyncio.wait_for(run(), timeout=timeout_s)
            return ToolResult(tool_call_id=call.id, name=call.name, output=output)
        except asyncio.TimeoutError:
            raise ToolExecutionError(f"Tool timed out: {call.name}")
        except Exception as e:
            raise ToolExecutionError(f"{call.name} failed: {e}")
