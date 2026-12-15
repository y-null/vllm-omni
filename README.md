# Generated outputs and JPEG timings for vllm-omni #12000

Base 427d1c317bc46b14dc610b2f28f1ec1a2d5484c3 then candidate e5af0934ceab361e804f43b4ef1c65f9c0fc0cf4. Ascend 910B1 physical card 6, one reservation, vLLM 0.35.0, openbmb/MiniCPM-o-4_5 default single-card Duplex, 16 sessions. Generated media is model output, not ground truth. No input video or checkpoint is included.

For the frame microbenchmark use the two checkouts, Hothan/Omni-DuplexEval revision de63329f76daa5e0c604363ef6a2c383dfba45f6 and a PR_correction mirror. Run python decode_pair.py BASE_CHECKOUT HEAD_CHECKOUT DATASET_DIR output.json with the head checkout on PYTHONPATH. The script asserts equality before three randomized paired rounds, recording submitted group elapsed time and pixel hashes.

For each service arm substitute the checkout, dataset and independent working directory placeholders in config.json. Add this repository’s hook directory and the checkout to PYTHONPATH to save each response as PCM16. Run the same test separately for each checkout.

    python -m pytest -p no:cacheprovider -o addopts='' -sv tests/dfx/perf/scripts/run_benchmark.py --test-config-file "$RUN/config.json" -m "full_model and npu and A3 and omni and cards_1" --run-level full_model

Eight warmups excluded, C8 x 66 same IDs. One pair. Both sides judged on one Qwen/Qwen2.5-VL-7B-Instruct server at cc594898137f460bfe9f0759e9844b3ce807cfb5 with video_url at 2 fps, 4 workers. Python paired.py recomputes the score and timing comparisons from the recorded metrics and per-ID judge verdicts. The CSV contains transcripts, timings and verdicts. Busy RTF uses the mean of per-ID generation time divided by output audio duration. No exclusions. This experiment does not establish a whole-service speedup.
