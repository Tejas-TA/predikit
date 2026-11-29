from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..ensemble import ModelEnsemble
    from ..tool import ModelTool


def to_openai_schema(tool: ModelTool | ModelEnsemble) -> dict:
    """Convert a ModelTool to an OpenAI function-calling schema dict."""
    schema = tool.input_schema.model_json_schema().copy()
    schema.pop("title", None)

    if hasattr(tool, "fixed_inputs") and tool.fixed_inputs:
        required = schema.get("required")
        if required:
            new_required = [f for f in required if f not in tool.fixed_inputs]
            if new_required:
                schema["required"] = new_required
            else:
                schema.pop("required", None)

    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": schema,
        },
    }
