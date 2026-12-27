# PR 12000 evidence
## Current BF16 verification · e3ea9f63c

Compared the PR branch point 7696ef585 against e3ea9f63c on the same Ascend 910B1 (device 0, vLLM Ascend v0.35.0). This comparison is against the pinned branch point, not a later moving main. Both used the bundled deployment YAML with 16 session admission and W8A8 off. Warm-up IDs 74 and 76–82 were excluded. The client saved received PCM after streaming, with the same recording change in both C8 runs.

| PR_correction, C8 | 7696ef585 | e3ea9f63c |
|---|---:|---:|
| Completed with final stage statistics | 66/66 | 66/66 |
| Mean Busy RTF | 1.8301 | 1.0433 |
| Busy RTF using baseline audio lengths | 1.8301 | 1.1637 |
| Mean server generation | 7.018 s | 4.473 s |
| Mean generated audio | 4.159 s | 4.635 s |
| First audio from stream start, mean | 21.923 s | 21.495 s |
| Benchmark wall time | 354.05 s | 353.02 s |
| Official text correction | 56/66 | 54/66 |
| Nonempty WAV matching server duration within 1 ms | 66/66 | 66/66 |
| Sampled C8 HBM peak | 55,088 MiB | 54,869 MiB |
| Stage 0 KV budget | 14.65 GiB | 11.21 GiB |
| Stage 0 blocks including null, inferred from utilization and capacity | 833 | 637 |

Busy RTF fell 43.0% (36.4% with baseline durations). Absolute generation was faster on 63/66. The mean remains above 1. Correction dropped 3.03 percentage points with losses on 11, 12, 28, 52 and gains on 32, 50. On 12 both texts say “No, she's sitting on a chair.” with different timing and opposite judge decisions. Scores are unchanged. On the earlier loss IDs 23 and 26 both missed, and on 68 both passed. No claim of unchanged accuracy or perceptual audio parity.

**16-session stress** — Baseline Stage 0 crashed with `No free indices`. The first baseline client also called a missing cancel method, so no valid paired interruption result exists. A one-row scheduler regression isolated a queued append retaining the old worker row. The candidate released it before admitting the peer, without discarding the session KV. The corrected client sent `response.cancel` after audio arrived. All 16 overlapped and returned cancelled, with 36–60 s of input per session. All 16 different follow-up samples completed on the same process (14 overlapping). No Stage 0 preemptions observed, sampled HBM peak 56,354 MiB. No identical active 250 ms PCM window was detected across sessions or waves. This check cannot rule out every speech error or prove all session caches wrapped.

**Startup** — The candidate accounted for 2,956.7 MiB before KV sizing including a 2,592 MiB Whisper pool. All eight captures shared one workspace. Fixed-grid qualification compared with stock SigLIP. Six logged native Talker checks agreed on codes and stops with zero maximum KV error. The scheduler fix affects duplex Stage 0 across models. Deployment defaults are unchanged. Scope approval and required hardware CI remain maintainer decisions.

Run `python audit.py` from this folder. Each arm has client-received WAVs (mono PCM16, 24 kHz), timed text and hashes in manifest.json, per-request stage metrics and per-ID official judge output with environment metadata removed. The audit uses 250 ms windows at 40 ms stride with a peak above 256, checking byte equality. Samples recorded every few seconds cannot establish instantaneous memory peaks. Stage 0 usable block counts are the common denominators of reported utilization fractions (832 and 636) plus the null block, consistent with logged capacities of 264493 and 202259 tokens at 40960 tokens per 129 blocks.

The protocol directory contains client-only patches and sanitized benchmark configurations. Replace WORK and MODEL with the local data directory and openbmb/MiniCPM-o-4_5 path. The mirror is Hothan/Omni-DuplexEval de63329f76daa5e0c604363ef6a2c383dfba45f6. Use the repository tests/dfx/perf/scripts/run_benchmark.py and official PR_correction judge Qwen/Qwen2.5-VL-7B-Instruct, video_url, 2 fps. For baseline use only the first two cohorts for C8. The main client patch preserves the failed stress attempt for provenance. Use the candidate client patch for future cancel testing. Older ablations use [server generation ms, server audio ms] by ID. They are historical experiments and cannot be summed or ascribed directly to this head. Codex assisted with validation.

## Follow-up with the same Stage 0 lifecycle

Only in matched16 and replay28.json, main means 7696ef585 plus the scheduler fix from e3ea9f63c. Candidate is e3ea9f63c. No change to the official 66-pair scores.

Run python check16.py. Same 910B1 device 7, stock single-card BF16 deployment, 16 admissions, identical two client waves, fresh server per arm, no intervening restart. Both clients used response.cancel at first audio. Inputs padded to at least 36 s for the cancellation wave. Both arms had 16/16 cancelled (16 overlapping), then 16/16 completed (14 overlapping). No observed Stage 0 preemptions. Sampled device HBM peaks 56497 vs 55008 MiB. Stage 0 usable KV blocks inferred from utilization denominators 832 vs 636, peak sampled utilization 31.49% vs 41.04%. Equal offered load, different KV budgets. Checks for shared active PCM windows do not establish perceptual parity or full cache wrap.

Separate device 0 C8 replay, IDs 28/11/12/52/32/50/23/68 twice per arm, real-time 1 s AV appends, Thinker request generators seeded with 42. replay28.json contains ID 28 trace triples [append sequence, history offset, token], including LISTEN 151705 and SPEAK 151706. Sequence is the model sampling boundary, not a per-encoder consumption timestamp. Only the sequence 15 trial corrected the dress color. All three sequence 14 trials discussed the violin. Two repeats do not identify a causal kernel or establish parity.
