"""Base matcher interface for incremental, character-level grammars."""

from abc import ABC, abstractmethod
from typing import Optional


class Matcher(ABC):
    """An immutable incremental matcher over single characters."""

    @abstractmethod
    def consume(self, ch: str) -> Optional["Matcher"]:
        """Return the matcher state after consuming ch, or None."""

    @abstractmethod
    def is_accepting(self) -> bool:
        """Return whether the input so far forms a valid complete value."""

    def is_complete(self) -> bool:
        """Return whether decoding should stop."""
        return self.is_accepting()

    def consume_str(self, text: str) -> Optional["Matcher"]:
        """Consume every character of text in order."""
        state: Optional[Matcher] = self
        for ch in text:
            if state is None:
                return None
            state = state.consume(ch)
        return state
