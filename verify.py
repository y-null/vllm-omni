import hashlib
import json
from pathlib import Path

import jiwer

for arm in ("base", "head"):
    refs, hyps = [], []
    for path in sorted(Path(arm).glob("*.json")):
        row = json.loads(path.read_text())
        assert hashlib.sha256(path.with_suffix(".wav").read_bytes()).hexdigest() == row["wav_sha256"]
        refs.append(row["normalized_thinker"])
        hyps.append(row["normalized_whisper"])
        result = jiwer.process_words(refs[-1], hyps[-1])
        for key in ("wer", "hits", "substitutions", "insertions", "deletions"):
            assert getattr(result, key) == row[key]
    assert len(refs) == 16
    result = jiwer.process_words(refs, hyps)
    print(arm, result.wer, result.substitutions, result.deletions, result.insertions)
