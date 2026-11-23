from typing import Protocol, runtime_checkable


@runtime_checkable
class QueryModel(Protocol):
    """A model reachable through queries, e.g. behind an API."""

    @property
    def name(self) -> str: ...

    @property
    def key(self) -> str:
        """Identifies the queried model, the name plus anything else its outputs depend on."""
        ...

    def first_tokens(self, prompts: list[str]) -> list[str]:
        """Return the most likely next token for each prompt, decoded and stripped, in prompt order."""
        ...
