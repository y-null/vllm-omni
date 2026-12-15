# MiniCPM-o 4.5 duplex replay records for vllm-project/vllm-omni#11868

Run `python verify.py` from this directory. It checks pair coverage and PCM fingerprints, recomputes per-response Audio RTF from generation time / generated audio duration, prints correct counts and mean RTF, and checks the original C16 48-33 generated PCM and transcript against the recorded answer. Blank answers count as incorrect. Q&A inputs, system logs and internal session identifiers are excluded.

| Revision | Measured sessions | Default pacing | Device |
|---|---:|---|---|
| [3d743f5d5](3d743f5d5.csv) | 1,352 | original, identical source tree to 07cb57e90 | L20X 0 |
| [6eea9219c](6eea9219c.csv) | 1,158 | earlier continuation after commit, reverted | L20X 7 |

Each primary group ran Basic first. Reverse groups ran Dual first. All groups used vLLM 0.35.0, FlashAttention and [the deployment configuration](deploy.yaml). Stage 0 and 1 sampling defaults include seed 42. No per-request seed override was specified. The WebSocket session uses temperature 0, audio and text, explicit commit, silence continuation enabled, listen-only overlap, and a forced listen count of history frames plus ceil(question seconds) minus one. The instruction was “Answer the last spoken multiple-choice question from what you observed. Say only the option letter.” History media was acknowledged before sending the next unit. The frozen spoken question was streamed in real time. Both arms use basic mode, 8000/6000 watermarks and the same question PCM. Only Dual enables basic_dual_span, with an 800-token earlier-span budget.

The JSON and WAV pairs in each revision directory come from its primary SOVBench C16 run. The WAV files contain the returned PCM16 samples, concatenated in event order without resampling. The model spoke the letter, so the output transcript field contains the answer and the separate text field is empty.

## Late input ordering

Run `python -m pytest -s /path/to/test_late_input.py` with the corresponding project checkout on PYTHONPATH. This is a CPU scheduler regression with the project's recording port and a simulated clock. Basic is active, with 40 ms sent at 400 ms elapsed. A real input frame is injected at 800 ms. The test counts submissions before the frame, after the frame and at the original 1250 ms deadline. The reverted revision recorded 1, 2, 2 (synthetic silence first). The restored schedule recorded 0, 1, 1 (real input first and stale silence skipped). This checks ordering only. It does not measure perceived audio continuity on a microphone.

## Additional replays on L20X 3

- [Basic only, C1](basic-pacing.tsv) compares the two revisions on the same physical card in separate server launches. The earlier-continuation version ran first. There are 169 matched inputs per revision. Original pacing vs earlier continuation scored 18/72 vs 18/72 on MemInStream (mean Audio RTF 0.55621 vs 0.45599) and 79/97 vs 79/97 on SOVBench (0.45426 vs 0.41902). No chosen option changed. This comparison isolates the code change on Basic, with possible run-order effects.
- [Late-frame timing](late-frame.json) records three separate C1 Basic WebSocket probes at each revision using the same recorded PCM. Approximately 800 ms after requesting commit, the client appended the first second of each question as a single new real audio unit. The arrival pairs are client event times relative to the commit request and PCM duration, both in milliseconds. First gap = max(0, second arrival − first arrival − first duration). These are estimated gaps for immediate playback without buffering. They do not measure speaker output or microphone barge-in. The three probes are excluded from the benchmark.
- [48-33 retention](48-33-retention.json) is a separate C16 Dual replay at 6eea9219c under the full 97-question SOVBench workload with a Python line probe at the scheduler's retained-unit update. It returned B, whereas the original archived session returned D. The original session lacks unit-level traces. The later replay cannot establish the original session's selection or explain the different answer.
