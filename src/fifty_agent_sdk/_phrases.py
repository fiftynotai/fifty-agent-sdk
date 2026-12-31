"""Cuts an answer into phrases to speak, as its text arrives.

A phrase ends after a line break, or where whitespace follows ``.``, ``!``,
``?`` or their Arabic, Urdu or Hindi form. After a full-width mark (``。``)
no whitespace is needed. Closing quotes and brackets stay with their phrase.
A phrase is cut only once it has a letter, so a list number goes with the text
after it. An abbreviation such as ``Dr.`` does end a phrase.
"""

from __future__ import annotations

from typing import Final

_ENDS: Final = frozenset(".!?…؟۔।")
_WIDE_ENDS: Final = frozenset("。！？")
_CLOSERS: Final = frozenset("\"')]}»”’」』）】")


class Phrases:
    """Takes a text in pieces of any size and returns its phrases, unchanged."""

    def __init__(self) -> None:
        self._seen = 0
        self._held: list[str] = []
        self._new_phrase()

    def _new_phrase(self) -> None:
        self._has_letter = False
        self._ended = False
        self._ended_wide = False

    def feed(self, delta: str) -> list[str]:
        """Add ``delta`` and return the phrases it completes."""
        phrases: list[str] = []
        start = 0
        for index, char in enumerate(delta):
            if char in _CLOSERS:
                continue
            cut: int | None = None
            if char in _ENDS or char in _WIDE_ENDS:
                self._ended = self._has_letter
                self._ended_wide = self._has_letter and char in _WIDE_ENDS
            elif char == "\n" or (self._ended and char.isspace()):
                cut = index + 1 if self._has_letter else None
            elif self._ended_wide:
                cut = index
            else:
                self._ended = False
            if cut is not None:
                phrases.append("".join(self._held) + delta[start:cut])
                self._held.clear()
                self._new_phrase()
                start = cut
            self._has_letter = self._has_letter or char.isalpha()
        self._held.append(delta[start:])
        self._seen += len(delta)
        return phrases

    def finish(self, text: str) -> list[str]:
        """Return the phrases of ``text``, the whole answer, not returned so far."""
        phrases = self.feed(text[self._seen :])
        rest = "".join(self._held)
        return [*phrases, rest] if rest.strip() else phrases


__all__ = ["Phrases"]
