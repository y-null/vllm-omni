# MiniCPM-o capacity, refill and final endpoint records

Frozen model-service source `bed37e268ad541f5d5bf1e3e67d1206aa6799640`, with recorded deployment overlays. Outgoing source `14074e94618ef98ae00ffac692273680aceb03fe` ships duplex3/turn4/H2004; its effective-config proof is in `artifacts/tiered-outgoing-equivalence-20261205.json`. Production Python/CUDA is unchanged since3c1. Only measurement collect_stats and the omitted cache flag's existing False default are normalized.

One L20X,143771MiB,SM8.9; Python3.12.13/vLLM0.34/Torch2.14/CUDA13/Transformers5.22.2/FlashInfer0.7.3. Model503e754, fixed English Seed-TTS1088, metadata SHA7cd29f701743e6c7033edbca764ddc0b979de8c4f4907eff5e5454682114661f. Chunk25/left3/CFM5/micro4 unchanged. No oversampling or shuffling, seed0. Native probes use the first16 fixed PR_correction/question inputs.

## Timed HTTP results

Per fresh service: C1/n32/w2, C4/n32/w4, C16/n256/w16, C32/n512/w32, C64/n1088/w0 twice. Both C64 passes are within one service, not independent service repeats. Shared duplex3 has two fresh services. All HTTP phases below completed every requested sample without failures. RTF is the arithmetic mean of audio_latency_s/audio_duration_s, independently recomputed from all1088 values per C64 pass.

| Profile | C1 RTF | C4 | C16 | C32 | C64 r1 | C64 r2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Duplex3 screen | 0.072855 | 0.107441 | 0.174384 | 0.257628 | 0.445362 | 0.439992 |
| Duplex3 final | 0.072099 | 0.096081 | 0.172926 | 0.259367 | 0.441471 | 0.436128 |
| Turn4 | 0.082566 | 0.107450 | 0.177264 | 0.258105 | 0.453769 | 0.436080 |
| H2004 corrected | 0.090882 | 0.109724 | 0.174085 | 0.259347 | 0.449766 | 0.433589 |
| Duplex2 candidate | 0.056526 | 0.098474 | 0.178379 | 0.269978 | 0.463121 | 0.462288 |
| H2004 old cache | 0.100678 | 0.148178 | 0.283550 | 0.458120 | 0.787852 | 0.822557 |

| Profile | C1 audio TTFP ms | C4 | C16 | C32 | C64 r1 | C64 r2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Duplex3 screen | 168.0 | 260.0 | 401.2 | 564.9 | 926.6 | 897.6 |
| Duplex3 final | 167.0 | 239.4 | 408.2 | 573.8 | 910.3 | 878.4 |
| Turn4 | 208.6 | 265.5 | 416.6 | 574.6 | 961.4 | 935.7 |
| H2004 corrected | 204.9 | 267.6 | 400.5 | 560.4 | 949.5 | 955.3 |
| Duplex2 candidate | 122.9 | 254.4 | 414.3 | 570.9 | 828.7 | 824.0 |
| H2004 old cache | 252.0 | 357.7 | 571.1 | 823.5 | 1296.6 | 1283.6 |

## Memory and startup scope

| Profile | Sampled startup MiB | Serving MiB | Effective constrained capacity MiB |
| --- | ---: | ---: | ---: |
| Duplex3 screen | 57375 | 77869 | 80999 |
| Duplex3 final | 57375 | 78033 | 80999 |
| Turn4 | 53476 | 71518 | 80999 |
| H2004 corrected | 67584 | 88626 | — |
| Duplex2 candidate | 54787 | 71064 | 80997 |
| H2004 old cache | 64384 | 85796 | — |

Available-memory pressure starts AFTER unconstrained startup, uses an idle CUDA allocation, and remains alive through timed generation. Subtract only its measured NVML contribution. Approximately2s sampling; not instantaneous/model-only peaks. Scoring loads after timing/pressure release and is excluded. H200 rows have no pressure. Final duplex3/H200 services use native300/600 startup deadlines (health440.1/548.1s); earlier screens use1200/1500. See per-phase memory JSONs and raw telemetry. This is NOT physical H100/H200 qualification. CI21782's H10081559MiB is a separate capacity observation; its no-async/max-sessions64 overlay is not this default16-session protocol.

## Native coverage and negative rounds

Selected duplex3 nativeC16 and corrected H2004 nativeC8 each have16/16 audio, busy/stall samples, final stage statistics, complete metadata, and no server/session errors or timeouts. Final acceptance checks are in `runs/tiered-final-acceptance-20261205.json`; scripts and all commands are retained.

- Duplex3 first C8:16/16 valid, busy1.062924/stall0.180660/responseTTFP507.928ms.
- Duplex3 final C16:16/16 valid, busy1.651238/stall0.302369/responseTTFP623.952ms. This is the service's FIRST native phase.
- Corrected H2004 C8:16/16 valid, busy1.000322/stall0.149420/responseTTFP540.452ms. One service, no independent repeated native-performance proof; C64 is comparable to duplex3 while memory is higher, not universally better.
- Duplex2 C8:16 protocol completions but only8 audio/6 busy+stall samples; Stage0 release timeouts. Subsequent C16 is16/16 valid, busy1.203469/stall0.211704, AFTER warming through C8. Do not compare its warm C16 mean directly to duplex3's first-native C16 or attribute its C8 failure to replica count. Cold JIT/encoder captures coincide with the failure, not a confirmed cause.
- Original H2004 C8:only8 audio/7 busy+stall samples. Its incomplete mean is not a16-sample performance comparison. HTTP C64 is valid and shows the slow non-fused path; corrected cache logs all4 fused CFM and slot pools.
- Initial duplex2 memory-helper calibration failed BEFORE traffic (CUDA/NVML total discrepancy). It is retained, with a separate corrected NVML retry; no successful service rerun was discarded.

Completed markers describe process completion, not standalone native acceptance. Both incomplete native rounds remain in raw JSON/logs. Different native concurrency, warmup and profile probes do not isolate individual flag contributions.

## Refill one-key comparison

Talker capacity16 only for this专项; production capacity remains64. C1 is a negative control. One independent service per arm, two C16 passes in each service. A C32-client/Talker16/n128/w0 diagnostic was registered before either arm began; it is NOT C16 performance. Existing info_once first hits during C16-r1 including warmup, so it cannot count timed triggers. See effective-diff/protocol JSONs.

| Phase | Off RTF | On RTF | Off TTFP ms | On TTFP ms |
| --- | ---: | ---: | ---: | ---: |
| c1 | 0.080742 | 0.081408 | 202.2 | 203.7 |
| c16-r1 | 0.179602 | 0.174309 | 414.4 | 411.5 |
| c16-r2 | 0.174022 | 0.170365 | 399.3 | 386.8 |
| refill-queue-probe | 0.312712 | 0.306713 | 824.8 | 823.0 |

C16 observed mean RTF improves2.53%, TTFP1.89%; text/input order matches and fixed-control-duration recomputation retains the improvement. This is not a stable-gain/significance proof. Capacity64 C1/C16 cannot reach the guard, so production omits the switch (existing False default); specific near-full layouts retain opt-in.

## Full quality and historical reuse

Final duplex3:1088 scored, WER2.3025375%, SIM0.86428555, UTMOS3.36203466. Corrected H2004:1088 scored, WER2.3275594%, SIM0.86424235, UTMOS3.36232594. No request/ASR/no-PCM/SIM/UTMOS failures. Turn adds32 new scores; its earlier two full1088 runs are reused. Small screens are not claimed as full validation.

Saved vectors are compared to prior automatic4, prior turn2 services, original main3 and original PR3 services; all24 paired-utterance descriptive95% intervals span zero.5000 bootstrap draws, seed42, historical repeats averaged per utterance first. This is not service-level uncertainty, multiple-testing-adjusted inference, equivalence or human listening. Earlier adverse/follow-up results remain in the parent evidence. See `runs/tiered-quality-historical-comparison-20261205.json` and the analysis script. WavLM is a proxy, not the official UniSpeech SV checkpoint.

All final full-set WAVs remain locally retained; the eight-sample subset below is included without audio editing or resampling. H200 small32 and full1088 shared save names; intermediate32 WAVs were overwritten, explicitly marked unavailable in quality-audio-provenance.json. Their score JSON remains independent; do not use later full WAVs as the pre-screen originals. Final1088 WAVs/scores remain intact.

## Actual generated HTTP PCM

Eight deterministic post-run selections from the two full-quality HTTP endpoints: first, last, highest WER, lowest SIM (first row on ties). These are actual generated24kHz mono16-bit WAVs, not reference recordings, timed-pass audio, newly generated demonstrations or native-duplex PCM. Exact target/ASR text, utterance IDs, scores, file hashes and source-quality hashes are in [samples.json](audio/samples.json). Worst examples are intentionally retained.

| Endpoint | Role | WAV | WER | SIM |
| --- | --- | --- | ---: | ---: |
| duplex-three-final | first | [audio](audio/duplex-three-final/first.wav) | 0.000000 | 0.852505 |
| duplex-three-final | last | [audio](audio/duplex-three-final/last.wav) | 0.000000 | 0.821259 |
| duplex-three-final | worst-wer | [audio](audio/duplex-three-final/worst-wer.wav) | 0.500000 | 0.771057 |
| duplex-three-final | lowest-sim | [audio](audio/duplex-three-final/lowest-sim.wav) | 0.000000 | 0.554508 |
| h200-recovered | first | [audio](audio/h200-recovered/first.wav) | 0.000000 | 0.846436 |
| h200-recovered | last | [audio](audio/h200-recovered/last.wav) | 0.000000 | 0.819551 |
| h200-recovered | worst-wer | [audio](audio/h200-recovered/worst-wer.wav) | 0.750000 | 0.800572 |
| h200-recovered | lowest-sim | [audio](audio/h200-recovered/lowest-sim.wav) | 0.000000 | 0.558116 |

This round's native probes retained text/chunks metadata and statistics, not PCM recordings. They establish completion/statistic coverage only. Older native output/continuity examples remain historical representatives, not audio from the new3/H200 endpoints. No new listening/continuity quality claim is made.

Selected-audio transport SHA256:ffdd136b23e873a0366486560cc66dd4aad5afd65bc986de79e7fd293e024c2c. The eight WAVs are byte-for-byte copies of their existing generated files; no GPU/model run was added.

## Reproduction and integrity

Use the shipped14074 defaults and shared `vllm serve` / `vllm bench serve --omni` entrypoints. The PR/recipe supplies runnable commands; raw manifests record every flag, warmup, result name and model source. Helpers contain only startup termination diagnostics, client phase orchestration, scoring checks and the external memory constraint; no inference/model policy patch. Records use ${RUN_ROOT}, ${FINAL_REPO}, ${MODEL}, ${SEED_TTS_DATA}, ${HF_HOME}, ${USER_DATA} placeholders in place of private execution paths. Replace literal placeholders and physical GPU1 consistently when replaying archived helpers; production YAML device0 is logical inside visibility. Do not run internal reservation records as a prerequisite for ordinary deployment.

New source checks:50 configuration cases passed (640 deselected,1 warning,10.45s), applicable full-PR hooks passed, committed worktree clean. The equivalence artifact records unchanged normal auto/turn configs on NPU/ROCm/XPU/MUSA; it does not qualify those services. At evidence assembly, target6e60b01c2 merged cleanly with the same CUDA KV binding fallback. The PR body and final review pin any newer target; no merged-tree model benchmark is claimed.

`export-index.json` maps original/published hashes and verifies1,280,148 JSON numeric values unchanged through path/account redaction. `raw-archive-index.json` lists494 original records and the archive SHA. The global root SHA256SUMS preserves all earlier1343 rows and appends this folder. Raw archive SHA256:0380c251f6d45915453e713e8ccedd84be2a1b85b21bef245978dd689eb460d6. All failed/partial experiments are retained; final outcome and acceptance are separate records.
