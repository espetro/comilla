"""Error rates computed from scratch (stdlib only).

No jiwer, no numpy: the harness must run anywhere with a Python interpreter.
The alignment is a standard Levenshtein DP over token sequences that also
reports substitutions, deletions and insertions, so a score can be explained
rather than just quoted.

Definitions:

* WER = (substitutions + deletions + insertions) / reference token count.
* CER = the same quantity over characters.

Aggregation is corpus-level (total errors over total reference units), which
is the standard choice and cannot be inflated by short clips.
"""

from __future__ import annotations

from dataclasses import dataclass

from .normalization import normalize

CER_PRIMARY_LANGS = {"ja", "zh", "ko"}


@dataclass(frozen=True)
class ErrorCounts:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    reference_units: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        if self.reference_units == 0:
            return 0.0
        return self.errors / self.reference_units


def _align(ref: list[str], hyp: list[str]) -> ErrorCounts:
    """Levenshtein alignment with backtrace, counting S/D/I."""
    n, m = len(ref), len(hyp)
    # cost[i][j] = cheapest cost for ref[:i] -> hyp[:j]
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        cost[i][0] = i
    for j in range(m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(
                cost[i - 1][j] + 1,  # deletion
                cost[i][j - 1] + 1,  # insertion
                cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),  # match/substitution
            )
    subs = dels = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            same = ref[i - 1] == hyp[j - 1]
            if cost[i][j] == cost[i - 1][j - 1] + (0 if same else 1):
                if not same:
                    subs += 1
                i -= 1
                j -= 1
                continue
        if i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            dels += 1
            i -= 1
            continue
        ins += 1
        j -= 1
    return ErrorCounts(subs, dels, ins, n)


def word_counts(reference: str, hypothesis: str, lang: str, version: str | None = None) -> ErrorCounts:
    ref = normalize(reference, lang, version).split()
    hyp = normalize(hypothesis, lang, version).split()
    return _align(ref, hyp)


def char_counts(reference: str, hypothesis: str, lang: str, version: str | None = None) -> ErrorCounts:
    ref = normalize(reference, lang, version).replace(" ", "")
    hyp = normalize(hypothesis, lang, version).replace(" ", "")
    return _align(list(ref), list(hyp))


def error_rate(
    reference: str, hypothesis: str, lang: str, version: str | None = None
) -> tuple[str, float, ErrorCounts]:
    """Return ``(metric_name, value, counts)`` for one reference/hypothesis pair."""
    metric = "cer" if lang in CER_PRIMARY_LANGS else "wer"
    if metric == "cer":
        counts = char_counts(reference, hypothesis, lang, version)
    else:
        counts = word_counts(reference, hypothesis, lang, version)
    return metric, counts.rate, counts


def metric_name(lang: str) -> str:
    return "cer" if lang in CER_PRIMARY_LANGS else "wer"


def aggregate(counts: list[ErrorCounts]) -> ErrorCounts:
    """Corpus-level aggregation: sum errors over sum reference units."""
    return ErrorCounts(
        substitutions=sum(c.substitutions for c in counts),
        deletions=sum(c.deletions for c in counts),
        insertions=sum(c.insertions for c in counts),
        reference_units=sum(c.reference_units for c in counts),
    )
