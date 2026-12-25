"""Recompute the paired results with Python 3, without any model dependencies."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def load(arm):
    folder = ROOT / arm
    data = read(folder / "benchmark.json")
    config = read(folder / "perf.json")[0]
    case = next(x for x in config["benchmark_params"] if x["name"] == "c8")
    ids = {int(i) for i in case["duplex_eval_ids"]}
    requests = data["duplex_request_metrics"]
    sessions = data["duplex_session_metrics"]
    by_id = {int(x["sample_id"]): x for x in requests}
    streams = {int(x["sample_id"]): x for x in sessions}
    assert len(ids) == len(requests) == len(sessions) == data["completed"] == 66
    assert ids == by_id.keys() == streams.keys() and data["failed"] == 0
    rows = {}
    for i in sorted(ids):
        r, s = by_id[i], streams[i]
        assert r["server_stats_final"] and set(r["server_stage_ids"]) == {0, 1, 2}
        assert r["session_id"] == s["session_id"] and s["audio_turn_count"] == 1
        turns = [t for t in s["server_stats"]["turns"] if t["audio"]]
        turn, = turns
        packet = min(turn["audio"], key=lambda p: p["emitted_ns"])
        assert turn["final"] and packet["response_id"] == r["response_id"]
        chunk = next(q for q in turn["chunks"] if any(w["stage_id"] == 1 for w in q["stage_work"]))
        judge = read(folder / "judge" / f"{i}.json")
        meta = read(folder / "responses" / f"{i}.meta.json")
        assert int(judge["id"]) == int(meta["id"]) == i
        assert judge["response_meta"] == meta and meta["response_done"]
        assert judge["protocol_pin"] == "ca3c122b4d4bf67afd6b18ea5e724b4561bdde48"
        rows[i] = dict(response_id=r["response_id"], stream_ms=s["stream_ttfp_ms"],
                       append_ms=r["client_ttfp_ms"], origin_ms=s["stream_ttfp_ms"] - r["client_ttfp_ms"],
                       chunk_seq=chunk["seq"], submitted_ns=chunk["submitted_ns"], emitted_ns=packet["emitted_ns"],
                       submit_to_emit_ms=(packet["emitted_ns"] - chunk["submitted_ns"]) / 1e6,
                       generation_ms=r["server_generation_ms"], audio_ms=r["server_audio_ms"],
                       busy=r["server_generation_ms"] / r["server_audio_ms"],
                       correct=int(judge["pr"]["all_success"]))
    return rows


def audit():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    a, b = load("main"), load("candidate")
    assert a.keys() == b.keys()
    for name, rows in [("main", a), ("candidate", b)]:
        print(name, "correction", sum(r["correct"] for r in rows.values()))
        for k in ("busy", "stream_ms", "append_ms", "submit_to_emit_ms"):
            print(k, round(mean(r[k] for r in rows.values()), 6))
    print("fixed main duration", mean(b[i]["generation_ms"] / a[i]["audio_ms"] for i in a))
    print("earlier", sum(b[i]["stream_ms"] < a[i]["stream_ms"] for i in a))
    print("later", [i for i in a if b[i]["stream_ms"] > a[i]["stream_ms"]])
    print("gains", [i for i in a if b[i]["correct"] > a[i]["correct"]])
    print("losses", [i for i in a if b[i]["correct"] < a[i]["correct"]])
    for key in ("stream_ms", "append_ms", "origin_ms"):
        print("delta", key, mean(b[i][key] - a[i][key] for i in a))
    with (ROOT / "pairs.csv").open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["id"] + [arm + "_" + k for arm in ("main", "candidate") for k in next(iter(a.values()))])
        for i in a:
            w.writerow([i, *a[i].values(), *b[i].values()])


if __name__ == "__main__":
    audit()
