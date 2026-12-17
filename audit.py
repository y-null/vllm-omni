import json
import wave
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def arm(path):
    config = read(path / "config.json")[0]["benchmark_params"]
    warm, measured = [set(case["duplex_eval_ids"]) for case in config]
    assert len(warm) == 8 and len(measured) == 8 and warm.isdisjoint(measured)
    benchmark = read(path / "benchmark.json")
    assert benchmark["failed"] == 0 and benchmark["completed"] == 8 and benchmark["max_concurrency"] == 8
    summary = read(path / "summary.json")
    assert summary["protocol_pin"] == "ca3c122b4d4bf67afd6b18ea5e724b4561bdde48"
    samples = {}
    for row in benchmark["duplex_request_metrics"]:
        key = str(row["sample_id"])
        assert key not in samples and row["server_stats_final"] and set(row["server_stage_ids"]) == {0, 1, 2}
        assert row["server_audio_ms"] > 0
        meta = read(path / "responses" / (key + ".meta.json"))
        assert meta["response_done"] and not meta["server_errors"]
        read(path / "responses" / (key + ".json"))
        with wave.open(str(path / "responses" / (key + ".wav"))) as audio:
            assert audio.getnframes() > 0
        score = read(path / "scores" / (key + ".json"))
        assert str(score["id"]) == key and score["protocol_pin"] == summary["protocol_pin"]
        samples[key] = row["server_generation_ms"], row["server_audio_ms"], int(score["pr"]["all_success"])
    assert set(samples) == measured
    passed = sum(v[2] for v in samples.values())
    rtf = mean(v[0] / v[1] for v in samples.values())
    assert abs(rtf - benchmark["mean_duplex_busy_rtf"]) < 1e-5
    assert passed == round(summary["pr"]["mean_all_success"] * 8)
    print(path, "Busy RTF", rtf, "correction", passed, "/8", "mean Busy ms", mean(v[0] for v in samples.values()))
    return samples


a, b = arm(Path("main")), arm(Path("candidate"))
assert a.keys() == b.keys()
print("fixed audio RTF", mean(b[k][0] / a[k][1] for k in b))
print("shorter Busy", sum(b[k][0] < a[k][0] for k in b))
for delta in (1, -1):
    print("gain" if delta == 1 else "loss", sorted(int(k) for k in b if b[k][2] - a[k][2] == delta))

