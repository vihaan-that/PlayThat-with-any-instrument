"""Semantic Scholar literature lookup. Reads S2_API_KEY from the project's .env (never printed).

  python3 tools/s2_search.py out.json "query one" "query two" ...
"""
import json, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

env = Path(__file__).resolve().parent.parent / ".env"
KEY = next((l.split("=", 1)[1].strip() for l in env.read_text().splitlines() if l.startswith("S2_API_KEY=")), "")
FIELDS = "title,year,venue,citationCount,externalIds,openAccessPdf,tldr,abstract"


def search(q, limit=8):
    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(
        {"query": q, "limit": limit, "fields": FIELDS})
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"x-api-key": KEY} if KEY else {})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r).get("data", [])
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(2 + 2 * attempt)
                continue
            return f"HTTP {e.code}"
    return "rate limited"


if __name__ == "__main__":
    out = {}
    for q in sys.argv[2:]:
        out[q] = search(q)
        time.sleep(1.1)  # keyed limit is 1 request/second
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    for q, rs in out.items():
        print(f"\n## {q}")
        if isinstance(rs, str) or not rs:
            print("  ", rs or "no results")
            continue
        for p in rs:
            tl = ((p.get("tldr") or {}).get("text") or (p.get("abstract") or ""))[:230]
            ax = (p.get("externalIds") or {}).get("ArXiv")
            print(f"- {p['title']} ({p.get('year')}, {p.get('venue') or '-'}, cites {p.get('citationCount')})"
                  f"{' arXiv:' + ax if ax else ''}\n    {tl}")
