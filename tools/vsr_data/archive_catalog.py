# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Build a candidates JSONL for archive_fetch.py from an archive.org search.

    uv run tools/vsr_data/archive_catalog.py OUT.jsonl [--query Q] [--rows N]

Default query is the gov.house.* SubRip-captioned set from
docs/research/2026-12-24-permissive-video-sources.md (~821 items, US federal
works). Rows carry identifier/title/licenseurl/language/date; archive_fetch.py
re-checks the license and the actual file list per item, so this catalog can be
coarse. advancedsearch caps rows per call, so larger catalogs paginate.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archive_fetch import USER_AGENT  # noqa: E402

SEARCH = "https://archive.org/advancedsearch.php"
DEFAULT_QUERY = 'identifier:gov.house.* AND mediatype:movies AND format:"SubRip"'
FIELDS = ["identifier", "title", "licenseurl", "language", "date", "collection"]
PAGE = 500  # rows per advancedsearch call


def search_page(query: str, page: int, rows: int) -> dict:
    # sort[] keeps deep pages stable; without it page 2 overlaps page 1.
    params = urllib.parse.urlencode({"q": query, "rows": str(rows),
                                     "page": str(page), "output": "json",
                                     "sort[]": "identifier asc"})
    fields = "&".join(f"fl%5B%5D={urllib.parse.quote(f)}" for f in FIELDS)
    url = f"{SEARCH}?{params}&{fields}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def collect(query: str, wanted: int) -> list[dict]:
    docs: list[dict] = []
    seen: set[str] = set()
    page = 1
    while len(docs) < wanted:
        response = search_page(query, page, PAGE)
        raw = response.get("response", {}).get("docs", [])
        num_found = response.get("response", {}).get("numFound", 0)
        found = [d for d in raw if str(d.get("identifier", "")) not in seen]
        for doc in found:
            seen.add(str(doc.get("identifier", "")))
        docs.extend(found)
        page += 1
        if len(raw) < PAGE or len(docs) >= num_found or not found:
            break
    return docs[:wanted]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="candidates JSONL to write")
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--rows", type=int, default=0, help="0 = whole result set")
    args = parser.parse_args(argv)

    docs = collect(args.query, args.rows or 10**9)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as sink:
        for doc in docs:
            ident = str(doc.get("identifier", ""))
            if not ident:
                continue
            row = {"identifier": ident, "title": doc.get("title"),
                   "licenseurl": doc.get("licenseurl"), "language": doc.get("language"),
                   "date": doc.get("date")}
            collection = doc.get("collection")
            if isinstance(collection, list):
                row["collection"] = collection
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(docs)} candidates -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
