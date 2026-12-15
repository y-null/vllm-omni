"""Run with Python 3.10+ from this directory to reproduce the paired scores."""
import csv
import hashlib
import json
import statistics
import wave
from collections import defaultdict
from pathlib import Path

for path in sorted(Path(".").glob("*.csv")):
    groups = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["run"], row["dataset"], row["concurrency"], row["arm"]
            assert row["case"] not in groups[key]
            assert abs(float(row["generation_ms"]) / float(row["audio_duration_ms"]) - float(row["audio_rtf"])) < 0.000001
            groups[key][row["case"]] = row
    for (run, ds, c, arm), cases in sorted(groups.items()):
        assert len(cases) == (72 if ds == "meminstream" else 97)
        if arm != "basic":
            continue
        dual = groups[run, ds, c, "dual"]
        assert cases.keys() == dual.keys()
        for case in cases:
            for field in ("gold", "question_pcm_sha256", "question_samples"):
                assert cases[case][field] == dual[case][field]
        scores, means = [], []
        for records in (cases, dual):
            scores.append(sum(r["answer"] == r["gold"] for r in records.values()))
            means.append(statistics.mean(float(r["audio_rtf"]) for r in records.values()))
        print(path.stem, run, ds, c, scores, [round(v, 5) for v in means], f"{means[1]/means[0]-1:+.2%}")
    for arm in ("basic", "dual"):
        stem = Path(path.stem) / arm
        raw = json.loads(stem.with_suffix(".json").read_text())
        row = groups["primary", "sovbench", "c16", arm]["sovbench/48-33"]
        assert row["answer"] == raw["outputs"]["response.output_audio_transcript.delta"].strip()
        with wave.open(str(stem.with_suffix(".wav"))) as audio:
            assert audio.getparams()[:3] == (1, 2, 24000)
            assert audio.getnframes() == float(row["audio_duration_ms"]) * 24
            assert hashlib.sha256(audio.readframes(audio.getnframes())).hexdigest() == raw["pcm16_output_sha256"]

