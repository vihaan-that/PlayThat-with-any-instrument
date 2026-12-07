"""Run pipeline.run for one recording in its own process (used by tests/test_datasets.py).

    python -m tests.run_item <audio> <work dir> <mode> <start> <end|-> <out.json>

A separate process can be hard-stopped at the per-item time limit (MuScriptor only checks for
cancellation between 5 s chunks, and one note-dense chunk can run for many minutes), and each item
starts with clean GPU memory instead of a test process that grows past 8 GB.
"""
import json
import sys
import time
from pathlib import Path


def main(argv):
    audio, work, mode, start, end, out = argv
    import pipeline
    t = time.time()
    result = pipeline.run(Path(audio), Path(work), mode, float(start), None if end == "-" else float(end))
    Path(out).write_text(json.dumps({"seconds": time.time() - t, "result": result}))


if __name__ == "__main__":
    main(sys.argv[1:])
