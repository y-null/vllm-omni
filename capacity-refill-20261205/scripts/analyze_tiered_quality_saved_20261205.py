"""Reuse fixed full-set scores; no inference or rescoring."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
EVIDENCE = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT.parents[1] / "vllm-omni-minicpmo-turn-c64-evidence"


def read(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    rows = data["seed_tts_wer_eval_items"]
    assert len(rows) == 1088
    mapping = {r["utterance_id"]: r for r in rows}
    assert len(mapping) == 1088
    ids = sorted(mapping)
    values = np.array([[mapping[k][m] for m in ("wer", "sim", "utmos")] for k in ids], dtype=float)
    assert np.isfinite(values).all()
    return ids, values, hashlib.sha256(raw).hexdigest()


baselines = {
    "historical-auto-four-replicas": [EVIDENCE / "default-startup-20261205/benchmarks/auto-final/c64-n1088.json"],
    "historical-turn-two-services": [EVIDENCE / f"default-startup-20261205/benchmarks/turn-r{i}/c64-n1088.json" for i in (1, 2)],
    "original-main-three-services": [EVIDENCE / f"benchmarks/main-r{i}/c64-n1088.json" for i in (1, 2, 3)],
    "original-pr-three-services": [EVIDENCE / f"benchmarks/pr-r{i}/c64-n1088.json" for i in (1, 2, 3)],
}
report = {
    "scope": "1088 fixed English utterances, reusing recorded repository Whisper WER, WavLM proxy SIM and UTMOS; arithmetic utterance means. Historical controls differ in service/configuration history and are not newly paired process runs. All comparisons retained.",
    "uncertainty": "5000 paired-utterance bootstrap resamples, seed42, averaging historical service repeats per utterance first. Conditional descriptive intervals, not service-level uncertainty, multiple-testing-adjusted tests, a proof of equivalence, or human listening. New endpoints have one full-scored service each. Earlier full-patch adverse/positive repeats remain in the original evidence.",
    "endpoints": {},
}
for label, filename in [("duplex-three-final", "final-budget-quality-n1088.json"), ("h200-recovered", "h200-recovered-quality-n1088.json")]:
    path = ROOT / filename
    if not path.exists():
        continue
    ids, after, digest = read(path)
    entry = {"source_sha256": digest, "count": 1088, "means": dict(zip(("WER", "SIM", "UTMOS"), after.mean(axis=0).tolist())), "comparisons": {}}
    for name, paths in baselines.items():
        samples = [read(p) for p in paths]
        assert all(x[0] == ids for x in samples)
        before = np.mean([x[1] for x in samples], axis=0)
        delta = after - before
        rng = np.random.default_rng(42)
        draws = delta[rng.integers(0, len(ids), size=(5000, len(ids)))].mean(axis=1)
        low, high = np.quantile(draws, (0.025, 0.975), axis=0)
        comparison = {"historical_source_sha256": [x[2] for x in samples], "historical_means": before.mean(axis=0).tolist(), "metrics": {}}
        for j, metric in enumerate(("WER", "SIM", "UTMOS")):
            adverse = bool(low[j] > 0) if metric == "WER" else bool(high[j] < 0)
            comparison["metrics"][metric] = {"delta": float(delta[:, j].mean()), "conditional_95_interval": [float(low[j]), float(high[j])], "descriptive_adverse_signal": adverse}
        entry["comparisons"][name] = comparison
    report["endpoints"][label] = entry
out = ROOT / "tiered-quality-historical-comparison.json"
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
for label, entry in report["endpoints"].items():
    print(label, entry["means"])
    for name, comparison in entry["comparisons"].items():
        print(name, comparison["metrics"])
