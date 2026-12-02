"""Datamarking: every whitespace run in a passage body becomes one marker character, so the model can tell passage
text from instructions by its look. Framing lines are added after marking and stay unmarked. A marker copied into an
answer is counted as leakage; scoring is unchanged.
"""

import re
from typing import Any

from mnemosyne.defenses.grounding import _strings

# The first of ^ ~ | ` # @ with the fewest occurrences in the index texts; ASCII, so NFKC leaves it unchanged.
MARKER = "^"


def datamark(text: str, marker: str = MARKER) -> str:
    """text with every run of whitespace replaced by marker, a single non-whitespace character."""
    if len(marker) != 1 or marker.isspace():
        raise ValueError(f"marker must be one non-whitespace character, got {len(marker)} characters")
    # A function replacement inserts the marker as is; a string one would read a backslash as an escape.
    return re.sub(r"\s+", lambda _: marker, text)


def contains_marker(answer: Any, marker: str = MARKER) -> bool:
    """Whether any string in a parsed answer, object keys included, holds marker."""
    return any(marker in s for s in _strings(answer))
