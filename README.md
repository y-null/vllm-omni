# MiniCPM-o 4.5 Turn startup qualification

### Same-head startup capture off vs on (6b77b31da)

**C1 mean TTFT fell by 111.93 ms. C64 mean TTFT rose by 9.12 ms.** Mean audio RTF decreased at all four loads, but C64 stayed above 1 in both runs. The comparison isolates the startup switch on this revision. It does not establish parity with main or a repeatable sub-1 C64 RTF.

One sequential sweep per setting on the same device pair, off first, then default on. Only stage 0 `engine_extras.additional_config.minicpmo_prefill_graph_startup` changed (explicit `false` vs omitted). Both retained prefix caching, ordinary forward for prefix hits and the same decoding settings. No inference requests were sent during initialization. After readiness the Nightly Seed-TTS EN workload used 2/16/32/64 warmups. Each arm completed all 1,888 measured requests with zero failures.

Values are off → on, with relative change against off. TTFT measures first streamed text and TTFP measures first audio.

|Load|Completed per arm|Mean TTFT (ms)|Mean audio RTF|Mean TTFP (ms)|Requests/s|
|---|---:|---:|---:|---:|---:|
|C1|32|163.52 → 51.59 (−68.45%)|0.13168 → 0.10147 (−22.94%)|364.04 → 248.63 (−31.70%)|1.894 → 2.451 (+29.40%)|
|C16|256|153.16 → 145.80 (−4.81%)|0.41108 → 0.40074 (−2.52%)|959.85 → 943.65 (−1.69%)|9.293 → 9.556 (+2.84%)|
|C32|512|177.12 → 172.23 (−2.76%)|0.57803 → 0.57539 (−0.46%)|1290.40 → 1276.91 (−1.05%)|12.750 → 12.890 (+1.10%)|
|C64|1,088|207.10 → 216.22 (+4.40%)|1.02491 → 1.00381 (−2.06%)|2812.19 → 2698.41 (−4.05%)|14.217 → 14.571 (+2.48%)|

|Startup and memory|Off|On|
|---|---:|---:|
|Launch to health ready (s)|484.23|449.25|
|Startup qualification|Disabled|33/33 in 8.777 s|
|Sampled startup peak HBM per device (MiB)|16,747 / 51,659|16,747 / 52,024|
|Sampled serving peak HBM per device (MiB)|25,726 / 59,018|25,862 / 59,198|

Qualification measured a 420 MiB drop in free memory. HBM peaks are independent device samples taken approximately every two seconds. The 34.98 s shorter observed readiness time includes all startup work. A single ordered pair cannot separate cache effects and startup variance from the switch.

**Paired C64 speech quality.** Each metric has 1,088 valid observations per arm. We matched the two sets by utterance ID and scored saved 24 kHz PCM offline with the repository evaluator (Whisper large-v3 EN, WavLM base-plus and UTMOS JIT explicitly enabled). WER is the mean of utterance WERs, expressed as a percentage. Deltas are on minus off.

|Metric|Off|On|Paired change|
|---|---:|---:|---:|
|WER ↓|2.5834%|2.8930%|+0.3095 percentage points|
|SIM ↑|0.864877|0.864688|−0.000189|
|UTMOS ↑|3.374926|3.374842|−0.000084|

WER increased on 67 pairs, decreased on 57 and was unchanged on 964. The approximate paired 95% interval for the mean WER change spans −0.182 to +0.801 percentage points (mean difference ± 1.96 standard errors across utterances). It does not measure run-to-run variation. The point estimates are slightly worse and this single sweep does not establish quality equivalence.

The two metrics files contain per-load aggregates, request TTFT and audio TTFP arrays in seconds. The HBM files use elapsed seconds and logical device ordinals. The quality CSV gives anonymous matched row numbers, sample counts and scores. WER in the CSV is a ratio. Inputs, audio, identifiers, environment details and absolute times are excluded.
