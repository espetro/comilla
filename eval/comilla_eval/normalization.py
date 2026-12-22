"""Versioned text normalization for recognition scoring.

Normalization is isolated here on purpose. It is the one part of scoring that
silently changes every historical number, so it carries an explicit version
constant and a registry of known versions.

Rules for this repository:

* A new normalization version is a new function ``_normalize_vN``. Old
  versions are never edited: a historical score must stay reproducible.
* Every score record stores the normalization version that produced it.
* Changing the default version requires a migration note in
  ``docs/eval-plan.md`` and a row in ``docs/decisions.md``. Cross-version
  comparison is only allowed when the record says so explicitly.

v1 is the frozen baseline: lowercase, strip punctuation except the
apostrophe, collapse whitespace. It matches the normalization used by the
stormhacks reference bench so numbers are comparable with it.
"""

from __future__ import annotations

import re
import unicodedata

NORMALIZATION_VERSION = "v1"
KNOWN_NORMALIZATION_VERSIONS = ("v1",)

_PUNCT_RE = re.compile(r"[^\w\s']", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def _normalize_v1(text: str, lang: str) -> str:
    """Frozen baseline normalization (v1).

    ``lang`` is accepted so future language-aware versions can slot in
    without changing the call signature.
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = text.replace("’", "'").replace("‘", "'")
    text = _PUNCT_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


_NORMALIZERS = {"v1": _normalize_v1}


def normalize(text: str, lang: str, version: str | None = None) -> str:
    """Normalize ``text`` for scoring under a named normalization version."""
    version = version or NORMALIZATION_VERSION
    try:
        fn = _NORMALIZERS[version]
    except KeyError:
        raise ValueError(
            f"unknown normalization version {version!r}; known: "
            f"{', '.join(KNOWN_NORMALIZATION_VERSIONS)}"
        ) from None
    return fn(text, lang)


def known_versions() -> tuple[str, ...]:
    return KNOWN_NORMALIZATION_VERSIONS
