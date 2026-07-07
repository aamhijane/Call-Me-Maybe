"""JSON schema matcher for constrained JSON generation."""

import re
from typing import List, Optional, Tuple
from .base import Matcher


class StringMatcher(Matcher):
    """Match a JSON string value."""

    def __init__(self, prefix: str = "", escaped: bool = False):
        self.prefix = prefix
        self.escaped = escaped

    def consume(self, ch: str) -> Optional["StringMatcher"]:
        """Consume a character."""
        if not self.prefix:
            return StringMatcher(ch, False) if ch == '"' else None

        if self.escaped:
            new_prefix = self.prefix + ch
            return StringMatcher(new_prefix, False)

        if ch == "\\\\":
            return StringMatcher(self.prefix + ch, True)

        if ch == '"':
            return StringMatcher(self.prefix + ch, False)

        return StringMatcher(self.prefix + ch, False)

    def is_accepting(self) -> bool:
        """Check if string is complete."""
        return self.prefix.count('"') >= 2 and self.prefix.endswith('"')


class NumberMatcher(Matcher):
    """Match a JSON number."""

    def __init__(self, prefix: str = ""):
        self.prefix = prefix

    def consume(self, ch: str) -> Optional["NumberMatcher"]:
        """Consume a character."""
        new = self.prefix + ch
        if not re.match(r'^-?(\d+)?(\.\d+)?([eE][+-]?\d+)?$', new):
            return None
        return NumberMatcher(new)

    def is_accepting(self) -> bool:
        """Check if valid number."""
        if not self.prefix:
            return False
        pattern = r'^-?(\d+)(\.\d+)?([eE][+-]?\d+)?$'
        return re.match(pattern, self.prefix) is not None


class ObjectMatcher(Matcher):
    """Match a JSON object."""

    def __init__(
        self,
        schema: List[Tuple[str, str]],
        state: str = "start",
        content: str = "",
    ):
        """Initialize with schema (param_name, param_type) pairs."""
        self.schema = schema
        self.state = state
        self.content = content

    def consume(self, ch: str) -> Optional["ObjectMatcher"]:
        """Consume a character."""
        if self.state == "start":
            if ch == "{":
                return ObjectMatcher(self.schema, "params", "")
            return None

        if self.state == "params" and ch == "}":
            return ObjectMatcher(self.schema, "done", "")

        return ObjectMatcher(self.schema, self.state, self.content + ch)

    def is_accepting(self) -> bool:
        """Check if object is complete."""
        return self.state == "done"


def build_object_matcher(schema: List[Tuple[str, str]]) -> Matcher:
    """Build a matcher for a JSON object with the given schema."""
    return ObjectMatcher(schema)
