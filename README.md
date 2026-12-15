# C8 PR_correction on Ascend 910B1 card 5

Baseline 442dfd8a3b32e060bb7e944906ffd942cf1a419a, then candidate 7c76b6e5da96e51f334ff8b198ffff41a2f19ce3. vLLM 0.35.0, stock openbmb/MiniCPM-o-4_5. One paired run.

## Reproduction

The two config.json files are identical after local path substitution. Run base first and then head on the same card. Set $REPO to each checkout, $RUN to a separate directory per arm, and $DATASET to the Hothan/Omni-DuplexEval mirror at de63329f76daa5e0c604363ef6a2c383dfba45f6 with the PR_correction physical split declared for the four parquet shards. Substitute these placeholders in config.json and use the same local model path in each. Add this evidence directory to PYTHONPATH to record the PCM before it is discarded by the client. Both runs included this same WAV-writing cost.

    python -m pytest -p no:cacheprovider -o addopts='' -sv tests/dfx/perf/scripts/run_benchmark.py --test-config-file "$RUN/config.json" -m 'full_model and npu and A3 and omni and cards_1' --run-level full_model

Run warm_c8 (8 separate clips) then c8 (66) on each server. The c8 directories contain the measured text and timed chunks, actual WAVs, audio hashes, stage and session metrics, and judge results. Use paired.py to recalculate the paired summary. Busy RTF is the unweighted mean of server_generation_ms divided by server_audio_ms. The sensitivity check uses the matching base server_audio_ms for both. Only pairs with a single final positive-duration response on each side enter those metrics. The correction denominator includes all 66 IDs regardless of timing. Judge with bench omni-duplex-eval evaluate using Qwen/Qwen2.5-VL-7B-Instruct revision cc594898137f460bfe9f0759e9844b3ce807cfb5, video_url, 2 fps, four workers and the same judge process for both arms.

