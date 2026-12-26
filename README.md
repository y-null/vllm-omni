# Option 4 paired measurements

One sequential two-device Seed-TTS EN Turn sweep per version, baseline first. The baseline is b839226cd. Option 4 was a local fresh-only prototype before the reset and row-varying qualification fixes. These records do not describe the later head.

Each metrics.json contains the numeric benchmark fields and the original per-request TTFT and audio TTFP arrays in seconds, in benchmark order. Phase keys give the phase index and concurrency. C1/16/32/64 measured 32/256/512/1088 requests after 2/16/32/64 benchmark warmups. RTF is dimensionless and throughput is measured in requests per second. The ready_s field comes from subtracting the launch timestamp from the readiness timestamp. Both agree with the monotonic durations to 0.001 s.

Each hbm.csv preserves all device-level samples. Times are relative to launch, rounded to milliseconds. Negative times precede launch. Device identifiers are remapped consistently across runs. Samples include other allocations on the same device. Inputs, outputs, absolute timestamps, host information and paths are omitted.

Source SHA-256 hashes for the runner and graph implementation, respectively

- Baseline: ce1d843c3a82cda89699702fe189cb5c5fe4430b1191d70344a68a416fbfd60e and 50f6898ba4e952f757460fdb15ef4f653a29acc764231bf620d0835e181853cb
- Option 4: 19a949e8bdf1aa341454e015aff36f8c9080bb904513abaf8aa976ad51e2b445 and b521b03fe6705211add759e7cf7fbe176a5b5eab7ba3fb0839660d880095444f

## Revised row-varying qualification

The revised directory is a separate four-level sweep after adding deterministic row-varying inputs and the startup opt-out. It is not a matched rerun of the baseline. All 33 startup graphs matched reference hidden states and KV writes. Qualification took 8.606 s with a free-memory delta of 419.5 MiB. The runner and graph SHA-256 hashes are f77fcc8741e2d90f01021493bed22f0f03c9766f7ad27eeddc09caf352a12a64 and b1c52b15c27038efa62f589e3cce4554472ecb52b19b3ec7b0b6950f60c95503.
