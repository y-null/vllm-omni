# MiniCPM-o Talker regression evidence for PR 12120

Source revision `ecee987bfc3e32565c11fe2584e4390f65849f79` from y-null/vllm-omni, merged with upstream `4c5109f88d4b79baf2470347b7e2599b22167549`. Run on 2026-12-14 with vLLM and vLLM-Ascend 0.35.0, Ascend 910B1 devices allocated by npu run inside the container. The Ready groups used one device and the Nightly used two with fresh compiler caches, the default Turn deployment and the test's 12 GiB Thinker KV override. Local copies of openbmb/MiniCPM-o-4_5, zhaochenyang20/seed-tts-eval (English), Whisper large-v3 and WavLM base-plus were used. The selector includes A3, but hardware detection skipped the A3 baseline comparisons on 910B.

[Selected log lines](excerpt.txt) and [four raw JSON records](records/) cover both test groups and the two Nightly cases. Both invocations exited 0.

```bash
pytest -s -v tests/platforms/npu/test_{qwen3_omni_model_state,minicpmo_long_prefill,npu_generation_forward_context,code2wav_graph_wrapper}.py -m 'core_model and cpu' --run-level core_model
pytest -q tests/platforms/npu/test_minicpmo_graph_qualification.py -m 'core_model and npu and A3 and omni' --run-level core_model
export BENCHMARK_DIR=tests/dfx/perf/results/minicpmo-4-5-a3-2card
mkdir -p "$BENCHMARK_DIR"
python -m pytest -s -v tests/dfx/perf/scripts/run_benchmark.py --assert-baseline --test-config-file tests/dfx/perf/tests/test_minicpmo_4_5_a3_2card.json -m 'full_model and omni and npu and A3 and cards_2' --run-level full_model
```

## Additional streaming request

One extra request to the same server after all timed requests, during offline scoring. It is excluded from the 1,888 benchmark requests. [Input](sample/input.json) identifies the public reference clip instead of embedding its bytes. The exact synthesis text is “Get the trust fund to the bank early.” The [returned text](sample/returned.txt) matches.

[Original SSE](sample/response.sse) contains four text events, two base64-encoded WAV events and the end marker. [Event times](sample/events.json) are elapsed seconds from the request start paired with each modality. [Final generated audio](sample/generated.wav) concatenates the decoded samples without the per-chunk headers. Both chunks were mono 24 kHz signed 16-bit PCM. The 26,880 and 32,640 frames yield 2.48 seconds. The SHA-256 of the concatenated PCM is `bc19b11f8c4e2bb29f2cbe0d896b9df6f0542709dd36a55b2fdbcfb87e8b179f`.
