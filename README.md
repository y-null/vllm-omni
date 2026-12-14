# MiniCPM-o 4.5 Duplex C8 verification for PR 11846

Base 442dfd8a3b32e060bb7e944906ffd942cf1a419a and candidate 45d525a138f3b5a9eda7f4390286f869b5861fac. One physical Ascend 910B1 (device 6), vLLM 0.35.0, torch-npu in image sha256:1156afdfeeb10391cd28c5384d3c4a05a09ee53942f2a264b6ea199b45ee8235. Stock openbmb/MiniCPM-o-4_5. Checkpoint config SHA256 b0c03cf9f0cfc1178ade50e4ba62727ca7a77aa6a6a71eda6668d8f289e96c1d and safetensors index SHA256 e578de05a95804bb15237a6fd7c236414e0160cd76751da82c9f7f0d134596e7. The runtime source trees were git archives, with the candidate constructed by applying all changed paths to a clean base export. All 17 changed files were hash checked.

## Reproduction

The two config.json files are identical after local path substitution. Run base first and then head on the same card. Set $REPO to each checkout, $RUN to a separate directory per arm, and $DATASET to the Hothan/Omni-DuplexEval mirror at de63329f76daa5e0c604363ef6a2c383dfba45f6 with the PR_correction physical split declared for the four parquet shards. Substitute these placeholders in config.json and use the same local model path in each. Add this evidence directory to PYTHONPATH to record the PCM before it is discarded by the client. Both runs included this same WAV-writing cost.

    python -m pytest -p no:cacheprovider -o addopts='' -sv tests/dfx/perf/scripts/run_benchmark.py --test-config-file "$RUN/config.json" -m 'full_model and npu and A3 and omni and cards_1' --run-level full_model

Run warm_c8 (8 separate clips) then c8 (66) on each server. The c8 directories contain the measured text and timed chunks, actual WAVs, audio hashes, stage and session metrics, and judge results. Use paired.py to recalculate the paired summary. Busy RTF is the unweighted mean of server_generation_ms divided by server_audio_ms. The sensitivity check uses the matching base server_audio_ms for both. Only pairs with a single final positive-duration response on each side enter those metrics. The correction denominator includes all 66 IDs regardless of timing. Judge with bench omni-duplex-eval evaluate using Qwen/Qwen2.5-VL-7B-Instruct revision cc594898137f460bfe9f0759e9844b3ce807cfb5, video_url, 2 fps, four workers and the same judge process for both arms.

## Tests and scope

headtests.txt records the deployment, encoder, Code2Wav batching and cross-reference tests on 910B1 device 5. head-cpu.txt covers CPU-marked graph wrapper and batching tests, overlapping the first suite. The backend CPU suite includes the worker warmup hook and reproduces the prior incomplete backend mock on base. The candidate fixture supplies an eval-mode flow and a speech window. checks.txt lists pre-commit outcomes.

This is a single paired comparison, with default model sampling. It cannot isolate individual optimizations, prove quality parity across runs, validate 16 concurrent sessions, or demonstrate CUDA device correctness or dual-card peak memory.
