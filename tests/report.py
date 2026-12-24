"""Per-style report card from tests/scores.json (written by the last pytest run that recorded scores).

    .venv/bin/python -m tests.report [scores.json] [--md]

Rows = style, columns = metric, cells = mean (n items). Rows marked * have no public dataset and are filled from the
user's own songs only (tests that record under a `[style|...]` node id, e.g. the `user` tests).
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
STYLES = ["western", "classical", "metal*", "jazzpop", "synthpop", "folk", "hiphop", "indian-film", "indian-classical"]
METRICS = ["melody_note_f1", "bass_note_f1", "instrument_note_f1", "all_note_f1", "chord_accuracy", "chord_majmin", "chord_sevenths",
           "beat_f", "downbeat_f", "meter_correct", "section_boundary_hit", "lyrics_wer", "tonic_cents_err", "sama_f",
           "raga_top3", "tala_top1", "key_accuracy", "style_accuracy", "tempo_err_pct"]
_ID = re.compile(r"\[([^|\]]+)\|")


def style_of(nodeid: str) -> str | None:
    m = _ID.search(nodeid)
    return m.group(1) if m else None


def aggregate(records: list[dict]) -> dict[str, dict[str, tuple[float, int]]]:
    """-> {style: {metric: (mean, n)}}; a style named `metal` fills the `metal*` row."""
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        s = style_of(r["test"])
        if s:
            acc[s + "*" if s + "*" in STYLES else s][r["metric"]].append(r["value"])
    return {s: {m: (sum(v) / len(v), len(v)) for m, v in ms.items()} for s, ms in acc.items()}


def _fmt_cell(m: str, v: tuple[float, int] | None) -> str:
    if v is None:
        return "-"
    if m == "tonic_cents_err":
        return f"{v[0]:.0f} ({v[1]})"
    if m == "tempo_err_pct":
        return f"{v[0]:.1f}% ({v[1]})"
    return f"{v[0]:.2f} ({v[1]})"


def render(agg, md=False) -> str:
    cols = [m for m in METRICS if any(m in agg.get(s, {}) for s in STYLES)] or METRICS[:6]
    head = ["style"] + cols
    rows = []
    for s in STYLES:
        cells = [_fmt_cell(m, agg.get(s, {}).get(m)) for m in cols]
        rows.append([s] + cells)
    if md:
        out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
    else:
        w = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
        fmt = lambda r: "  ".join(c.ljust(w[i]) for i, c in enumerate(r))
        out = [fmt(head), fmt(["-" * x for x in w])] + [fmt(r) for r in rows]
    out.append("\n* no public dataset: user's own songs only.  cells = mean (n).  lyrics_wer, tonic_cents_err, tempo_err_pct: lower is better.")
    return "\n".join(out)


def main(argv=None):
    a = [x for x in (sys.argv[1:] if argv is None else argv)]
    md = "--md" in a
    paths = [x for x in a if not x.startswith("--")]
    path = Path(paths[0]) if paths else HERE / "scores.json"
    try:
        records = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        print(f"no scores at {path}: {e}")
        return 1
    print(render(aggregate(records), md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
