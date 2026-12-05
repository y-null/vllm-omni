# Shared CUDA default-startup validation

These derived records qualify the shipped shared CUDA defaults and inherited turn deployment, separately from the historical turn-overlay experiments in the parent directory.

- Target/merge base: ec4b3cb5021a84a44b9f28757136262b78b43d4f.
- Final measured model source: db6f229a5ec471de4b43f3e0be2228ef637229b4.
- Outgoing source: 909b0c936af2ed924b0e1c7d453c117c70da861b, only two capacity-documentation changes after the measured model source.
- One L20X per real service, TP1, private CUDA MPS. Four Code2Wav processes share that card.
- Python3.12.13, vLLM0.34.0, Torch2.14.0/CUDA13.0, Transformers5.22.2, FlashInfer0.7.3.
- Model openbmb/MiniCPM-o-4_5 snapshot503e754207c94da6bb26850b4469f367c9ea3582.
- Seed-TTS English1088, metadata SHA256 7cd29f701743e6c7033edbca764ddc0b979de8c4f4907eff5e5454682114661f. Codec defaults retained: seed42, temperature0.8, top_k100, top_p0.8, repetition penalty1.05, chunk25/left3/CFM5.

## Native ordinary HTTP qualification

Native vllm CLI, no metadata accelerator, performance YAML/CLI overrides or extended internal startup bounds. Each fresh service: C1/n32/w2, C16/n256/w16, C32/n512/w32, C64/n1088/w0. All1938 generation requests per service, including50 warmups, completed; all1088 C64 WAVs scored with repository Whisper WER, WavLM embedding-cosine SIM (not official UniSpeech SV) and UTMOS after generation timing.

| Run | Source | C1 RTF | C16 RTF | C32 RTF | C64 RTF | WER (%) | SIM | UTMOS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| auto-before-cap | 1e75bf01b | 0.082098 | 0.178574 | 0.255550 | 0.450491 | 2.3091 | 0.864439 | 3.362067 |
| turn-r1 | 1e75bf01b | 0.085788 | 0.173119 | 0.258080 | 0.444114 | 2.2473 | 0.864408 | 3.362015 |
| turn-r2 | 3b5969be1 | 0.083819 | 0.254330 | 0.262137 | 0.449084 | 2.3374 | 0.864324 | 3.362151 |
| auto-final | db6f229a5 | 0.080020 | 0.174082 | 0.262583 | 0.446636 | 2.3357 | 0.864175 | 3.362252 |

Every C64 repeat is below0.5 and passes original WER<=5%/SIM>=0.8 gates. Retain the turn-r2 C16 slowdown; its cause is unknown. First two services precede the unused-batch32 pruning and explicitly set spawn/TOKENIZERS_PARALLELISM=false; turn-r2/final automatic/realtime leave both native defaults. The turn-r2 and final source have identical resolved default/turn runtime arguments, connectors and duplex options; the later HF mapping fix preserves descendant flags. See source-equivalence JSONs.

All benchmark numeric fields and scoring vectors are retained exactly, with original raw JSON hashes. Every scored WAV has its hash and was checked nonempty/nonconstant. Actual generated media selection is first4/highest-WER/lowest-SIM/longest-duration, deduplicated. See audio-validation.json for texts, ASR, selection and hashes. Reference audio is not redistributed. No human listening claim.

Descriptive new-versus-historical quality intervals are in default-new-vs-historical-quality-20261205.json. Different mode/device and historical baseline mean this is not current-main noninferiority or equivalence. Initial adverse historical SIM evidence remains in the parent directory.

## Real native duplex, C8

Pinned current main versus candidate, same physical GPU,120 official PR_correction IDs/question mix, unchanged cached-HF order/seed0, no warmups. Input source order and verbatim media hashes are in inputs; inputs themselves are not redistributed. Total video4514.588306s. Only statistics collection is added, preserving the full original session configuration and admission16. This is a performance/protocol check, without judge-based answer accuracy.

busy RTF and stall ratio aggregate sessions with valid final statistics; no-audio sessions and missing final-stat records are explicitly counted rather than treated as zero. These metrics are different from HTTP audio RTF.

| Arm | Completed/failed | Audio sessions | Valid busy/stall sessions | Mean busy RTF | Mean stall ratio | Mean server first-audio (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| main | 120/0 | 109 | 105 | 1.445768 | 0.413829 | 493.701 |
| candidate | 120/0 | 111 | 109 | 1.414983 | 0.488734 | 503.006 |

The full-sample stall ratio increases and mean first-audio rises9.3ms; do not interpret this pair as an across-the-board realtime speedup. On104 common responses with valid statistics in both arms, busy RTF1.443701 to1.186160 and stall ratio0.417483 to0.367442. Candidate-only valid records include large outliers; all unmatched records and paired values are retained. This intersection does not replace the full-sample results. One service per arm cannot establish repeatability or causality.

The detailed completion, timeout, missing-stage/final-stat and sample-count audit is default-realtime-audit-20261205.json. See raw per-response and session metric exports under realtime-records.

### Actual post-timed audio

After each primary120 round, a separate warm-service C8/n8 diagnostic retains actual PCM/chunks/timestamps/text/response.done. The only client observer retains EventCollector instances; it writes files after the native CLI completes. The primary120 client is unmodified. Exact helper input and hash are published.

Player starts from first PCM with no extra buffer; repository compute_continuity_stats,100ms deficit threshold. Results below are response-level and not primary benchmark RTF numbers or listening tests.

| Arm | Probe sessions | Audio responses | Continuous responses | Max playback deficit (s) |
| --- | --- | --- | --- | --- |
| main | 8 | 8 | 1 | 1.238407 |
| candidate | 8 | 8 | 1 | 1.249624 |

### Invalid/withdrawn experiments

- realtime-invalid-overlay: first main attempt replaced the complete duplex_session mapping with collect_stats alone, resetting admission16 to1. Four requests completed,116 capacity rejections. Preserved failure/commands/stats YAML and server rejection excerpts, excluded from performance conclusions. Corrected comparison copies every original session field.
- capacity-withdrawn: supplemental idle available-memory pressure was stopped during startup to prioritize realtime qualification. Preserve withdrawal and termination records; no capacity-success inference.

## Capacity

Final automatic default sampled whole-device serving peak82,378MiB=80.447265625GiB. Approximately2s NVML samples cover startup through generation; benchmark_end_time, recorded before metrics and scoring, marks the cutoff. The filtered CSV and hashed original are linked in default-final-serving-memory-20261205.json. Later scorer loading is excluded.

Streaming-audio graph arena3.59 to2.06GiB, saving1.53GiB there; this arena reduction does not establish matching whole-device peak savings. This is neither instantaneous nor model-only/live allocation. It does not qualify H10080GB deployment or define a universal minimum-memory requirement.

## Tests and source identity

- 754 CPU config/model regressions passed,3 CUDA deselected.
- 1516 CUDA/shared regressions passed,2warnings,0skips; source89e0f3291 has identical production Python/CUDA test blobs to measured db6.
- H200 inheritance test reproduces1failed/1passed on pre-fix3b; final db6 keeps every original HF flag.
- Applicable hooks pass on db6; final two documentation files pass hooks on909b0c936, clean worktree.
- Original admission/private-cache baseline regressions4failed/7passed remain in historical parent evidence.

These are whole-patch/default qualifications, not per-component E2E ablations. Other GPUs, other languages, NPU/ROCm services and the explicit async_prefix CI profile remain unqualified by these service runs.

Local account/host/device identifiers are redacted. export-audit.json records original/derived hashes and numeric preservation checks. The repository SHA256SUMS covers published files except itself. Audio files are actual model-generated outputs, not ground truth.
