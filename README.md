# MiniCPM-o 4.5 validation artifacts

The records below describe the historical explicit turn-overlay validation. See [shared default-startup and realtime-duplex qualification](default-startup-20261205/README.md) for the newer native CLI runs, merged-target validation, memory limits and mixed realtime results.

These are evaluation records and **model-generated audio**, separate from the optimization code diff.

- Measured main baseline: `80a7d9286cf34b0973fe1fd525a0d1c0c63db23b`.
- Measured optimization source: `20289603d7f30ca533bf0a4c97ba3854ab22abbf`.
- Historical published code head: `40d22ead224a950bd844cbc38c570f315c3d799e`; its only later change is matching recipe startup/logging flags already used in the measurements.
- Historical review target: `ec4b3cb5021a84a44b9f28757136262b78b43d4f`. Its conflict-free merge was inspected statically, with a [bounded runtime gap](target-review.json).
- One NVIDIA L20X, 143771 MiB memory, driver570.133.20; four same-card Code2Wav processes through MPS, TP1. Python3.12.13, Torch2.14.0/CUDA13.0 build, vLLM0.34.0, Transformers5.22.2, FlashInfer0.7.3.
- [MiniCPM-o-4_5](https://huggingface.co/openbmb/MiniCPM-o-4_5) snapshot `503e754207c94da6bb26850b4469f367c9ea3582`.
- English [Seed-TTS-Eval](https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval), 1088 unique utterances /666 reference WAVs; metadata SHA256 `7cd29f701743e6c7033edbca764ddc0b979de8c4f4907eff5e5454682114661f`.
- Benchmark seed0, unchanged codec seed42/temperature0.8/top_k100/top_p0.8/rep_penalty1.05; chunk25/left3/CFM5. Repository Whisper-large-v3 WER, WavLM-base-plus embedding cosine SIM and UTMOS.

## Full benchmark records

[Results summary](results-summary.json), [resolved deployment](effective-deploy.yaml), [source identity](source-identity.json).

Each service runs C1/n32/w2, C16/n256/w16, C32/n512/w32, C64/n1088/w0. All1938 HTTP generation responses per service, including warmups, were200; timed C64 completes1088/1088 with full quality scoring. No dataset oversampling/shuffling. Scoring follows generation timing.

| Order | Record directory | C64 mean RTF |
| --- | --- | --- |
| 1 | [main1](benchmarks/main-r1) | 0.805346 |
| 2 | [PR1](benchmarks/pr-r1) | 0.448519 |
| 3 | [PR2](benchmarks/pr-r2) | 0.463813 |
| 4 | [main2](benchmarks/main-r2) | 0.819144 |
| 5 | [PR3](benchmarks/pr-r3) | 0.452976 |
| 6 | [main3](benchmarks/main-r3) | 0.769414 |

Mean C64 RTF:0.797968 to0.455103 (-42.97%). Every PR repeat is below0.5. All original WER<=5% and SIM>=0.8 gates pass.

The JSON files are **sanitized derived exports**: numeric benchmark fields, returned synthesis texts, per-request audio/stage records, full scoring vectors, reference/ASR text and generated-WAV SHA256 are retained. Local tokenizer/audio filesystem paths and execution metadata are omitted. Each export records the SHA256 of its unmodified original JSON. Reference audio is not redistributed here. The deployment export substitutes model-cache paths with environment placeholders. Model/data remain attributable to their upstream sources.

The same distribution-metadata scan accelerator is installed before the CLI entry point in both arms and remains active for each process. It changes Python package-metadata discovery without model, scheduler or request-handler overrides. Reproduction uses the regular vLLM CLI and the existing recipe at the outgoing code head. No startup-time speedup is claimed. The [exact CLI-helper input snapshot](inputs/metadata_accelerator.py.txt) has SHA256 `843cae8cbd54f5b06023744729c21465a3e3f6902163b16b9ec6c957063a6844`, matching every benchmark manifest. It is an audit input, not a proposed production helper.

## Quality qualification and limitations

The [original four-service analysis](quality-initial-four.json) detected a tiny conditional SIM decrease (delta-0.00032568,95% interval[-0.00064126,-0.00000889]). That adverse result is retained. One additional fixed PR/main pair was [recorded before its full-set data](follow-up-protocol.json). No source/config/gate changes or discarded repeats.

Across all six services, mean per-utterance WER:2.30432% vs2.38220%; SIM:0.86454136 vs0.86441564; UTMOS:3.36222850 vs3.36201997. The six-service descriptive paired-utterance intervals span zero. The third-pair SIM difference is positive, with an interval spanning zero. These are5000 bootstrap resamples,seed42, averaging three service repeats per arm first. The follow-up was selected after the initial signal: these are **not optional-stopping-corrected significance tests or a proof of equivalence**. Service/scheduling dependence, only3 services/arm, and shared references limit inference. SIM uses the repository WavLM proxy rather than the official UniSpeech SV checkpoint.

The [largest mean SIM-decrease example](audio/fullset-largest-sim-decrease/samples.json) includes the actual outputs for all six services and their exact target/ASR text. This is an explicitly selected worst-decrease example, not a typical or best-case sample.

## Actual streaming media, chunks and text

All [main](streaming/main) and [PR](streaming/pr) cold64/warm64/long1 packet timelines are included. A player consumes from first PCM with no added buffer; the continuity budget is100ms. Fresh means new service without generation warmups, with previously compiled files still on disk. Probes ran after the original four full sweeps and before the fixed follow-up pair; they do not provide native RTF results.

- Cold C64:main31/64 continuous,max deficit0.628201s; PR64/64,max0.
- Warm C64:both64/64 continuous,max0.
- Long reply:both48.2s /49chunks /DONE /WER0; final ASR sentence is complete.
- [main long full WAV](audio/main-long1/final.wav), [its chunks](audio/main-long1), [exact returned text/times](streaming/main/long1-packets.json), [ASR/quality](streaming/main/long1-metrics.json).
- [PR long full WAV](audio/pr-long1/final.wav), [its chunks](audio/pr-long1), [exact returned text/times](streaming/pr/long1-packets.json), [ASR/quality](streaming/pr/long1-metrics.json).
- [main worst-cold playback example](audio/main-cold64/final.wav) and [matching PR text](audio/pr-cold64/final.wav), with actual chunks and timelines.

[Saved-WAV small-cohort SIM diagnostic](stream-sim-diagnostic.json):64 matched utterances, cold/warm passes;32 exact same-WAV repeated embedding computations give zero difference. It does not replace the full-set adverse result. No human listening result is claimed.

## Regression and hook evidence

- [Baseline regression output](logs/baseline-regressions.log), [counts](logs/before-suite.json):4failed/7passed; pytest exit1 is the expected reproduced baseline failure.
- [Candidate CUDA/CPU output](logs/candidate-regressions.log), [counts](logs/candidate-suite.json):1508passed,0failures/errors/skips,2warnings,154.11s.
- [All applicable hooks on outgoing40](logs/precommit-outgoing.log), with clean source state; [original/export log hashes](logs/source-records.json).

Only private filesystem/account/device identifiers are redacted in text logs. Public fields and audio are checked against their original measurements; [SHA256SUMS](SHA256SUMS) covers every published file except itself.

This is a whole-patch comparison. There is no per-component E2E ablation, H100/NPU/ROCm/duplex service qualification, other-language qualification or runtime qualification of the newer target merge. Audio assets are synthetic MiniCPM-o model outputs, not reference recordings or ground truth.
