import csv
import hashlib
import json
import wave
from pathlib import Path

import jiwer

rows = list(csv.DictReader(open("per_request.csv", encoding="utf-8-sig")))
for c, n in [(16, 96), (32, 128)]:
    ids = []
    for arm in [0, 1]:
        group = [r for r in rows if int(r["c"]) == c and int(r["enabled"]) == arm]
        ids.append({r["id"] for r in group})
        assert len(group) == len(ids[-1]) == n
        stem = f"q{arm}-main-speech-c{c}"
        for r in group:
            with wave.open(str(Path("audio") / (stem + "-" + r["id"] + ".wav"))) as f:
                assert hashlib.sha256(f.readframes(f.getnframes())).hexdigest() == r["pcm"]
            a = jiwer.process_words(r["ref"], r["hyp"])
            assert (a.substitutions, a.deletions, a.insertions) == tuple(int(r[k]) for k in ("S","D","I"))
        results = json.loads(Path(stem+".json").read_text())
        assert results["ok"] == n
        edits = sum(int(r[k]) for r in group for k in ("S","D","I"))
        print(stem, sum(r["answer"] == r["pred"] for r in group), edits / sum(int(r["n"]) for r in group), n / results["wall"])
    assert ids[0] == ids[1]
