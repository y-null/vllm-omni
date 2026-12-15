"""Paired acceptance report: base vs head over 66 judged IDs."""
import csv
import json
import os

BASE = os.path.join("base", "c8")
HEAD = os.path.join("head", "c8")
TOTAL = 66

def load(arm):
    with open(os.path.join(arm, "judge.json"), encoding="utf-8") as f:
        judge = json.load(f)
    with open(os.path.join(arm, "metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    return judge, metrics


def as_pass(v):
    assert isinstance(v,bool)
    return v


def index_metrics(metrics):
    from collections import defaultdict
    groups=defaultdict(list)
    for r in metrics["duplex_request_metrics"]:
        if r.get("server_stats_final") is True and (r.get("server_audio_ms") or 0)>0 and r.get("server_generation_ms") is not None:
            groups[str(r["sample_id"])].append(r)
    return {k:v[0] for k,v in groups.items() if len(v)==1}


def id_key(sid):
    return (0, int(sid), "") if sid.lstrip("-").isdigit() else (1, 0, sid)


def main():
    bj, bm = load(BASE)
    hj, hm = load(HEAD)
    bp = {str(k): as_pass(v) for k, v in bj["per_id"].items()}
    hp = {str(k): as_pass(v) for k, v in hj["per_id"].items()}
    assert set(bp) == set(hp), "ID sets differ: only-base=%s only-head=%s" % (
        sorted(set(bp) - set(hp)), sorted(set(hp) - set(bp)))
    assert len(bp) == TOTAL, "expected %d identical judged IDs, got %d" % (TOTAL, len(bp))

    ids = sorted(bp, key=id_key)
    base_score = sum(bp[i] for i in ids)
    head_score = sum(hp[i] for i in ids)
    gained = [i for i in ids if hp[i] and not bp[i]]
    lost = [i for i in ids if bp[i] and not hp[i]]
    both_pass = [i for i in ids if bp[i] and hp[i]]
    both_fail = [i for i in ids if not bp[i] and not hp[i]]

    with open("paired.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "base_pass", "head_pass", "change"])
        for i in ids:
            change = ("both_pass" if bp[i] and hp[i] else "lost" if bp[i]
                      else "gained" if hp[i] else "both_fail")
            w.writerow([i, int(bp[i]), int(hp[i]), change])

    bmi, hmi = index_metrics(bm), index_metrics(hm)
    from statistics import mean
    cohort_ids=[i for i in ids if i in bmi and i in hmi]
    cohort=dict(count=len(cohort_ids),excluded_ids=[i for i in ids if i not in cohort_ids])
    for tag,arm in (("base",bmi),("head",hmi)):
        def avg(f):
            return mean(f(arm[i],bmi[i]) for i in cohort_ids) if cohort_ids else None
        cohort[tag]=dict(busy_rtf=avg(lambda x,b:x["server_generation_ms"]/x["server_audio_ms"]),
                         fixed_base_rtf=avg(lambda x,b:x["server_generation_ms"]/b["server_audio_ms"]),
                         generation_ms=avg(lambda x,b:x["server_generation_ms"]),
                         audio_ms=avg(lambda x,b:x["server_audio_ms"]))
    summary = {
        "total_ids": len(ids),
        "total_possible": TOTAL,
        "base_score": base_score,
        "head_score": head_score,
        "delta": head_score - base_score,
        "gained_ids": gained,
        "lost_ids": lost,
        "gained_count": len(gained),
        "lost_count": len(lost),
        "both_pass_count": len(both_pass),
        "both_fail_count": len(both_fail),
        "cohort": cohort,
    }
    with open("summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(json.dumps(summary))

main()
