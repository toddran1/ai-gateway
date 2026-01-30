from pydantic import BaseModel, Field
from typing import Any, Dict, List, Literal, Optional

class ToolSpec(BaseModel):
    name: str
    description: str
    # JSON Schema-like (simple) for arguments
    parameters: Dict[str, Any] = Field(default_factory=dict)

class ToolCall(BaseModel):
    id: str
    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)

class ToolResult(BaseModel):
    tool_call_id: str
    name: str
    output: Any

class AgentRequest(BaseModel):
    model: str = "gpt-4o-mini"
    messages: List[Dict[str, Any]]  # keep flexible for now
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=600, ge=1, le=4096)
    # If true, we simulate tool calling without an LLM key (for learning)
    simulate_tools: bool = False

class AgentResponse(BaseModel):
    model: str
    output_text: str
    tool_results: List[ToolResult] = Field(default_factory=list)
