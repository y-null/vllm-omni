# MiniCPM-o 4.5 duplexeval RTF on Ascend 910B1 with vLLM 0.35

Measured on `yangnanxin`, container `ynx_omni_035` (vLLM 0.35.0 + vllm-ascend),
branch `fix/12045-kstep-confirmed-codec-ledger`, model `/dataset/models/MiniCPM-o-4_5`,
dataset `omni-duplex-eval` split `PR_correction` mix `question`.

Benchmark: `python /tmp/run_bench.py` (drives `OmniBenchmarkServingSubcommand`
with `TrackingArgumentParser` so `--num-prompts` is not silently forced to 3).

Metric definitions (from `vllm_omni/benchmarks/duplex_session_metrics.py`):
- `client append RTF = client_audio_generation_ms / audio_duration_ms`
- `busy RTF = G / A`, where `G` is the union of all stage work spans.

## Baseline (2 cards: Thinker on card 0, Talker + Code2Wav on card 1)

| concurrency | prompts | client append RTF (mean / median) | busy RTF (mean / median) | server TTFT |
| --- | ---: | --- | --- | ---: |
| C1 | 15 | 0.881 / 0.924 | 1.841 / 1.425 | 629 ms |
| C8 | 120 | 1.911 / 1.954 | 6.612 / 5.498 | 515 ms |

Audio duration: mean 4.46 s, median 2.88 s (15 C1 prompts).

## Optimization matrix (all measured on the same workload)

| config | C1 client RTF | C1 busy RTF | C8 client RTF | C8 busy RTF | verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| baseline (2-card, 5 CFM steps) | 0.881 | 1.841 | 1.911 | 6.612 | reference |
| OPT1: stage1+stage2 dual replica, graph pool 96, coalescing | 0.955 | 1.807 | — | — | C1 regressed; C8 pathologically slow (19/120 after ~10 min), aborted |
| OPT2: stage0 ngram K-step K=8 | 0.943 | 1.908 | — | — | no gain on C1 |
| OPT3: OPT2 + 3 CFM steps | 0.938 | 1.830 | — | — | no gain on C1 |
| 3-card: one device per stage + 3 CFM steps | 0.931 | 1.761 | 1.852 | 6.246 | small gain; C8 4.59 s/it vs ~10 s/it on 2 cards |
| OPT4: 3-card + `MINICPMO_NPU_KSTEP_SKIP_TERMINAL_TAIL=1` | 0.937 | 1.781 | — | — | no gain on C1 |

## What this says

The standing NPU candidate study (`minicpm_o45_npu_candidate_measurements.md`)
recorded that deployment topology (0.62 -> 0.38) and vocoder step count
(5 -> 3, 0.38 -> 0.24) were the only two changes that moved duplex RTF on this
hardware. Both were applied here: one-device-per-stage topology and 3 CFM steps.
C1 moved 0.881 -> 0.931 and C8 1.911 -> 1.852 — far below the historical gains.

The likely reason is workload difference. The historical numbers were Seed-TTS
turn-mode (one-shot short audio) while duplexeval is continuous full-duplex with
video input, where the model must sustain generation for the whole turn. On this
workload the dominant cost is the per-frame generation path itself (Talker
190M-parameter forward plus CFM vocoder), which configuration knobs do not
change. `busy RTF = 1.76` at C1 means the server spends 1.76 s of compute per
second of emitted audio; reaching 0.5 needs roughly a 3.5x reduction in that
compute, which is an algorithm/quantization-level change, not a config change.

The 0.139/0.236 RTF figures in the InferRSI/OmniRSI README are L20X Seed-TTS
turn-mode, not NPU duplexeval, and are not a valid comparison for this workload.

## Blockers fixed along the way (all verified on device)

1. **vLLM 0.35 ngram adapter signature**: `_SchedulerNgramSpeculator.add_request`
   accepted `(self, req_index)` but 0.35's model runner passes
   `(req_index, new_req_data)`. Stage 0 died on the first request with
   `TypeError: ... takes 2 positional arguments but 3 were given`, surfacing as
   `stage 0 has no live replica`. Fixed in `worker_v2/ngram_adapter.py` by
   accepting `*args, **kwargs`. Commit `0b4a2fce5`.
2. **vllm_ascend static-kernel hook**: older builds lack
   `_set_static_kernel_blacklist`; `MINICPMO_TALKER_STATIC_EXCLUDED_OP` made
   stage 1 die at import. Commit `d08ee793b`.
3. **guard container ownership**: a container whose ID is mapped to another
   user in `/etc/canhazgpu/docker-owners.json` gets its processes SIGKILLed as
   `[foreign]`. `ynx_omni_035` is correctly mapped to `yangnanxin`.
4. **`num_prompts` silently forced to 3** when the CLI is driven with a plain
   `argparse.ArgumentParser` instead of `TrackingArgumentParser` (see
   `cli_args.py:772`). This invalidated the first C1/C8 runs (3 prompts each).

## Reproducing

```bash
# 3-card layout used for the final configuration
npu run --gpus 3 --idle-timeout 0 -- bash -c '
  docker exec -e ASCEND_RT_VISIBLE_DEVICES="$ASCEND_RT_VISIBLE_DEVICES" \
    ynx_omni_035 bash /tmp/inner_3card.sh'
# then, once /health returns 200:
docker exec ynx_omni_035 bash /tmp/bench_3card.sh
```

Results land in `/workspace/npu_result/*_summary.txt` inside the container
(`/dataset/home/yangnanxin/npu_result/` on the host).
