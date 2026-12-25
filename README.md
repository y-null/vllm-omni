# PR 12000 · default BF16 · C8 × 66

[Main benchmark](main/benchmark.json) · [PR benchmark](candidate/benchmark.json) · [All paired IDs and packet timestamps](pairs.csv) · [Audit](audit.py)

These are the original full-run JSONs from one sequential pair on the same Ascend 910B1. The 8 warm-up items are excluded. The measured commits precede the merge in 538ee937e. Each arm used its checked-in deployment YAML. W8A8 was off and the optional JPEG library was absent. The candidate had an external memory probe during Whisper initialization.

| Measure | [main b839226c](https://github.com/vllm-project/vllm-omni/commit/b839226cdc4ac480124551552978cebe446741f1) | [PR 5994be82](https://github.com/y-null/vllm-omni/commit/5994be825ea21031a58c96d70b6d67fb14fb1cec) |
|---|---:|---:|
| Completed with final server stats | 66 | 66 |
| Mean Busy RTF | 1.746948 | 1.075060 |
| Fixed main audio length | 1.746948 | 1.126469 |
| Stream start to first audio received (ms) | 21871.9 | 21482.4 |
| Latest append to first audio received (ms) | 449.1 | 665.6 |
| First chunk with Talker work submitted to first audio emitted (ms) | 1073.7 | 684.5 |
| Official correction | 57/66 | 57/66 |

## Verify the comparison

Run `python audit.py` with Python 3.10+ from a checkout of this evidence branch. It checks SHA256SUMS, joins session and request records by sample ID, checks the first emitted packet's response_id against the request in each arm, verifies terminal coverage and judge metadata, and regenerates pairs.csv. Response IDs are specific to each run. The two clocks used for client and server intervals remain separate.

Stream start includes real-time input playback. The latest-append timer can reset every second. Mean stream time fell 389.5 ms while the selected append shifted 606.0 ms earlier, so the append interval increased 216.5 ms. First audio arrived earlier on 61 IDs and later on 23, 25, 26, 42 and 49. The first chunk with Talker work is a server diagnostic and can precede the first nonempty audio packet. None of these measures is end-of-speech latency.

## Files and provenance

- main/ and candidate/ contain the benchmark JSON, harness perf.json, deployment YAML, selected runtime provenance and source hashes, timed text and .meta.json under responses/, official per-ID scores and judge JSONL under judge/, and summary.json. Original absolute paths describe the measurement environment. Adapt them before a new run.
- candidate/whisper-memory.json contains the three allocation snapshots. Device free memory after capture is a point observation.
- Runtime image digest sha256:1156afdfeeb10391cd28c5384d3c4a05a09ee53942f2a264b6ea199b45ee8235. Model openbmb/MiniCPM-o-4_5. Both runtime.json files include the model config hash. A full weight digest was not recorded.
- Official Qwen/Qwen2.5-VL-7B-Instruct judge revision cc594898137f460bfe9f0759e9844b3ce807cfb5, protocol ca3c122b4d4bf67afd6b18ea5e724b4561bdde48.
- The run retained packet timing, durations and transcripts. Generated PCM/WAV was not saved. Waveform playback cannot be verified from these files. No dataset media is included.

Hothan/Omni-DuplexEval PR_correction input shard SHA-256 values, in shard order 0 through 3, checked on the retained mirror.

```
03df1399f3a6c50deafa207e954d957dddd6a13ac066223c269c8ff447c8b440
76060ca193478fbe7f139c4aa50ab8a62adf69693e2ead86771fd9f0be4df2ef
c4f79825cbeca8c4b007de3d3bbe0594e2c5b09edcda2ac7e643269f151c57e1
213fd11199a493d049c5f31897cbe7eb40b7f49a61df01b6973b830673cc2626
```
