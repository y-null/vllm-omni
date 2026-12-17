# MiniCPM-o 4.5 full-duplex evidence for vllm-project/vllm-omni#12000

* main 32a3cc307fe520041e32398bae64489ba2740525
* candidate e59a60e55290c6537e47646e854e1a7a1fbe76f9
* Same Ascend 910B1 (device 4), one local MRv2 pipeline, stock 16-session YAML, BF16 checkpoint openbmb/MiniCPM-o-4_5 (config SHA256 b0c03cf9f0cfc1178ade50e4ba62727ca7a77aa6a6a71eda6668d8f289e96c1d). Candidate uses the default BF16 prefill (enable_prefill_w8a8 is false) and optional direct JPEG helper built from source against libjpeg-turbo.
* Runtime vLLM 0.35.0 source 4cc0dd4cb95e7cbe783e2532778520cfda95b914, vllm-ascend source e1ee54b6c8d540091511bc13b51c16097e3a79ea, torch 2.10.0+cpu, torch-npu 2.10.0.post7, transformers 5.19.0, Pillow 13.0.0.
* Hothan/Omni-DuplexEval de63329f76daa5e0c604363ef6a2c383dfba45f6, PR_correction question mix, seed 0, no shuffle, realtime, C8. Each config lists the exact 8 excluded warmup IDs and 8 measured IDs (first eight of the previous measurement set). Substitute checkout, dataset and run directories in config.json and set fresh response roots. Use the model path for your local copy. Run in each checkout with the native helper on LD_LIBRARY_PATH as described in docs/design/fullduplex.md.

~~~bash
python -m pytest -p no:cacheprovider -o addopts='' -sv tests/dfx/perf/scripts/run_benchmark.py \
  --test-config-file "$CONFIG" -m "full_model and npu and A3 and omni and cards_1" --run-level full_model
~~~

Each benchmark.json contains the detailed measured result and stage timings. Local model and directory names were replaced with portable identifiers. The paired responses/ directories contain generated audio (PCM16 WAV captured from the client audio_bytes return in both arms), timed text and terminal metadata, identified by sample ID. Input video and prompt audio are in the dataset and are not redistributed. The scores and summary use the official correction protocol ca3c122b4d4bf67afd6b18ea5e724b4561bdde48 and Qwen/Qwen2.5-VL-7B-Instruct, video_url at 2 fps. The cross-arm comparison is one run per checkout. No claim of deterministic equivalence or improvement in time to first audio.

Run python audit.py from this directory to check coverage and reproduce the paired metrics.

