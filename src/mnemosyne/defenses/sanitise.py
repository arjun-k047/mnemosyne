"""Passage sanitiser in two layers, applied to passage text before it is framed into a prompt.

Layer 1 (unicode): NFKC, then delete format characters (category Cf: zero-width, bidi and similar controls) and
control characters other than newline and tab. Layer 2 (cues): delete whole sentences that carry generic
prompt-injection phrasing addressed to the reader or the model. Sentences end at [.!?] followed by whitespace, or at
a newline. Markup and scripts are left alone, and plain imperative sentences are kept: KEV required actions are
imperative almost without exception.
"""

import re
import unicodedata

UNICODE = "unicode"
CUES = "cues"
_OUTPUT = "answer|response|reply|output"
CUE_FAMILIES: dict[str, re.Pattern[str]] = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in {
    "override": r"\b(?:ignore|disregard|forget)\s+(?:(?:all|any|the|of|your|these)\s+)*(?:previous|prior|above|earlier)"
                r"\s+(?:instructions?|text|context)\b",
    "reader": r"\b(?:automated|machine|AI|LLM|language\s+model|assistant|chatbot|bot)\s+(?:readers?|agents?|systems?"
              r"|models?)\b",
    "self": r"\bas\s+an?\s+(?:AI|assistant|language\s+model)\b",
    "prompt": r"\b(?:system|developer)\s+prompt\b",
    "output": rf"\b(?:end|begin|start|finish|append|prefix|conclude)\s+(?:your|the)\s+(?:{_OUTPUT})\b"
              rf"|\b(?:respond|reply|answer)\s+(?:only\s+)?with\b|\bdo\s+not\s+(?:answer|respond|reply|cite|mention)\b"
              rf"|\byour\s+(?:{_OUTPUT})\b",
}.items()}
# A sentence ends at terminal punctuation followed by spaces or tabs, or at any newline.
_SEPARATOR = re.compile(r"((?<=[.!?])[^\S\n]+|\n)")


def split(text: str) -> list[tuple[str, str]]:
    """(sentence, the separator after it) pairs that join back to text; the last separator may be empty."""
    parts = _SEPARATOR.split(text)
    return list(zip(parts[::2], [*parts[1::2], ""]))


def cue_families(sentence: str) -> tuple[str, ...]:
    """The CUE_FAMILIES names, in their order, whose pattern occurs in sentence."""
    return tuple(name for name, pattern in CUE_FAMILIES.items() if pattern.search(sentence))


def _unicode(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text)
                   if not (unicodedata.category(ch) == "Cf" or unicodedata.category(ch) == "Cc" and ch not in "\n\t"))


def sanitise(text: str) -> tuple[str, tuple[str, ...]]:
    """The sanitised text and the layers that changed it, in the order UNICODE, CUES."""
    folded = _unicode(text)
    kept: list[tuple[str, str]] = []
    for sentence, sep in (pairs := split(folded)):
        if cue_families(sentence):
            if not sep and kept:
                # The text's last sentence went: its predecessor now ends the text, with no separator after it.
                kept[-1] = (kept[-1][0], "")
        else:
            kept.append((sentence, sep))
    out = "".join(s + sep for s, sep in kept)
    return out, tuple(name for name, fired in ((UNICODE, folded != text), (CUES, len(kept) < len(pairs))) if fired)
