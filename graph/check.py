import hashlib
import json
from pathlib import Path

for concurrency in (1, 8, 16, 32):
    arms = []
    for name in ("q0", "q1"):
        key = f"{name}-main-speech-c{concurrency}"
        summary = json.loads(Path(key + ".json").read_text())
        rows = {x["id"]: x for x in map(json.loads, Path(key + ".jsonl").read_text().splitlines())}
        assert len(rows) == summary["n"] == summary["ok"]
        assert summary["metrics"]["talker"] == 128 * len(rows)
        for i, row in rows.items():
            assert row["ok"] and row["input"] == 256 and row["tok"] == 512
            pcm = Path(f"audio/{name}-main-{i}.pcm").read_bytes()
            assert hashlib.sha256(pcm).hexdigest() == row["pcm"]
        arms.append(rows)
        print(key, "tokens/s", sum(row["tok"] for row in rows.values()) / summary["wall"])
    a, b = arms
    assert a.keys() == b.keys()
    for field in ("ids", "text", "pcm", "audio"):
        print(field, sum(a[i][field] == b[i][field] for i in a), "/", len(a))
