"""comilla_eval: the evaluation harness core.

The harness is the scorer of record for Comilla (AGENTS.md rule 1, nothing
grades itself). Agents may propose experiments and run this harness; they may
not write score records by hand. Every record in ``eval/results.jsonl`` is
written by :mod:`comilla_eval.records` and only from a harness run.

Stdlib only. No torch, no onnx, no numpy: recognition runs in an external
backend process so the harness stays fast, dependency-free and portable.
"""

__version__ = "0.1.0"
