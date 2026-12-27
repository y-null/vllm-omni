"""Run with Python 3 in the evidence directory."""
import array
import hashlib
import json
import wave
from collections import Counter, defaultdict
from pathlib import Path

for arm in ("main", "candidate"):
    windows = defaultdict(set)
    for wave_name in ("wrap16", "reuse16"):
        directory = Path("matched16") / arm / wave_name
        rows = []
        statuses = Counter()
        for file in sorted(directory.glob("*.json")):
            row = json.loads(file.read_text())
            rows.append(row)
            assert not row["errors"]
            statuses.update(row["statuses"])
            with wave.open(str(file.with_suffix(".wav"))) as w:
                assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 24000, 2)
                pcm = w.readframes(w.getnframes())
                assert any(pcm)
            for offset in range(0, len(pcm) - 11999, 1920):
                buf = pcm[offset:offset + 12000]
                if max(map(abs, array.array("h", buf))) > 256:
                    windows[hashlib.sha256(buf).digest()].add(file)
        assert len(rows) == 16
        overlap = max(sum(y["start"] <= x["start"] < y["end"] for y in rows) for x in rows)
        print(arm, wave_name, "peak overlap", overlap, dict(statuses))
    print(arm, "shared active windows", sum(len(v) > 1 for v in windows.values()))
