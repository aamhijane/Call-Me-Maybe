"""Data models and JSON I/O."""

import json
import os
from typing import List, Dict, Any
from pydantic import BaseModel, Field


# ============================================================================
# DATA MODELS
# ============================================================================

class ParamSpec(BaseModel):
    """Parameter specification."""
    type: str


class FunctionDef(BaseModel):
    """Function definition."""
    name: str
    description: str = ""
    parameters: Dict[str, ParamSpec] = Field(default_factory=dict)


class PromptItem(BaseModel):
    """Single prompt."""
    prompt: str


class CallResult(BaseModel):
    """Generated function call."""
    prompt: str
    name: str
    parameters: Dict[str, Any] = Field(default_factory=dict)


# ============================================================================
# JSON I/O
# ============================================================================

def load_json(path: str) -> Any:
    """Load JSON file."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_functions(path: str) -> List[FunctionDef]:
    """Load and validate functions."""
    data = load_json(path)
    if not isinstance(data, list):
        raise ValueError("Functions must be a JSON array")
    return [FunctionDef.model_validate(item) for item in data]


def load_prompts(path: str) -> List[PromptItem]:
    """Load and validate prompts."""
    data = load_json(path)
    if not isinstance(data, list):
        raise ValueError("Prompts must be a JSON array")
    return [PromptItem.model_validate(item) for item in data]


def save_results(path: str, results: List[CallResult]) -> None:
    """Save results to JSON file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = [r.model_dump() for r in results]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
