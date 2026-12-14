# MiniCPM-o 4.5 single-card Duplex C8 confirmation

The merge base is 1f880ae6ad052b67db8f9d5e58d3c6d956ade0a1. The candidate is 192bb7194dcf0fcb212fbbd6be3c615facbf845b. These are separate server starts, in that order, under one reservation on Ascend 910B1 device 5 with vLLM 0.35.0 and the stock openbmb/MiniCPM-o-4_5 checkpoint.

For each checkout, use the matching config.json with tests/dfx/perf/scripts/run_benchmark.py. Substitute $REPO, $RUN, $DATASET and a local checkpoint path. The dataset directory contains the four unmodified PR_correction shards from Hothan/Omni-DuplexEval revision de63329f76daa5e0c604363ef6a2c383dfba45f6 under data/ and names the physical Hugging Face split PR_correction. Enable the supplied sitecustomize.py on PYTHONPATH for both runs. It saves the PCM returned by the benchmark client to WAV in the same call used to measure the output, adding the same filesystem operation to both runs.

Use warm_c8 only for warmup. Each c8 folder contains that arm's timed response texts and chunks by sample ID, corresponding 24 kHz WAVs, audio hashes and durations, and benchmark metrics including per-stage timings. Config and startup excerpts replace machine-specific paths. Tests ran separately on device 0.

Compute mean Busy RTF from duplex_request_metrics with server_stats_final and positive server_audio_ms. Each of the eight IDs has one such response in each arm. The fixed-duration sensitivity check divides each server_generation_ms by the corresponding base server_audio_ms before averaging. A single short run cannot establish the full 66-clip result, quality parity, or concurrent admission at 16 sessions.
