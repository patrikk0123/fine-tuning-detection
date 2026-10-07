from typing import Protocol, runtime_checkable


@runtime_checkable
class QueryModel(Protocol):
    """A model reachable through queries, e.g. behind an API."""

    @property
    def name(self) -> str: ...

    def first_tokens(self, prompts: list[str]) -> list[str]:
        """Return the most likely next token for each prompt, decoded and stripped, in prompt order."""
        ...
