"""How the test texts of all languages are stacked into one array."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextIndex:
    """Rows of a stacked ``[num_langs * num_docs, ...]`` array, the first language's block first."""

    num_langs: int
    num_docs: int

    def __post_init__(self) -> None:
        if self.num_langs <= 0 or self.num_docs <= 0:
            raise ValueError(f"num_langs and num_docs must be positive, got {self.num_langs}, {self.num_docs}.")
