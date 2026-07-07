"""Choice matcher for selecting from a list of options."""

from typing import List, Optional
from .base import Matcher


class ChoiceMatcher(Matcher):
    """Match one of several complete strings."""

    def __init__(self, choices: List[str], prefix: str = ""):
        """Initialize with choices and optional prefix."""
        self.choices = choices
        self.prefix = prefix

    def consume(self, ch: str) -> Optional["ChoiceMatcher"]:
        """Consume a character."""
        new_prefix = self.prefix + ch
        # Check if any choice starts with new_prefix
        matching = [c for c in self.choices if c.startswith(new_prefix)]
        if not matching:
            return None
        return ChoiceMatcher(self.choices, new_prefix)

    def is_accepting(self) -> bool:
        """Check if current prefix is a complete choice."""
        return self.prefix in self.choices

    def is_complete(self) -> bool:
        """Check if we've selected a complete choice."""
        return self.is_accepting()
