# MiniCPM-o 4.5 Duplex JPEG verification

| Arm | vLLM-Omni revision |
| --- | --- |
| base | cc2dd52ec34aeaacbaceaae0514ee25326a2b6ef |
| head | b0a8e0fba0f0a3eb5871486dcdb5ce4384ace6c3 |

Use openbmb/MiniCPM-o-4_5 and vLLM 0.35.0 on Ascend 910B1. The dataset mirror contains the four original PR_correction parquet shards from Hothan/Omni-DuplexEval revision de63329f76daa5e0c604363ef6a2c383dfba45f6 under data/. Its Hugging Face dataset card declares PR_correction as the physical split.

## CPU frame decoding

Run `python decode_pair.py BASE_CHECKOUT HEAD_CHECKOUT DATASET decode.json` with the candidate package on PYTHONPATH. The script extracts both actual decode methods and alternates them under the same runtime. It samples frames 0, 3 and 6 at 1 fps for the eight timed video IDs. All 24 RGB buffers, modes and sizes matched. The JSON contains pixel hashes, all timings and three randomized order seeds. Each iteration submits one frame per worker and measures wall time until the group completes. Each seed includes a warm pass and five measured passes. Compare within a worker count.

## C8 service check

Both servers ran on physical device 6 in a single reservation, base then head. Use tests/dfx/perf/scripts/run_benchmark.py with each config.json and replace $REPO, $DATASET, $RUN and the checkpoint with local paths. The test label was retained from the previous Duplex harness. Enable this directory on PYTHONPATH for sitecustomize.py to save the actual PCM from both arms during timing. The warm_c8 and c8 folders are separate. Each folder contains transcripts, 24 kHz WAVs, per-ID hashes and the timing metrics. The eight timed IDs each have one final server response. Recompute fixed-duration Busy RTF as the mean of server_generation_ms divided by the corresponding base server_audio_ms.

The timed sets were scored in one Qwen/Qwen2.5-VL-7B-Instruct judge process, revision cc594898137f460bfe9f0759e9844b3ce807cfb5, using bench omni-duplex-eval evaluate, video_url, 2 fps and four workers. See c8/judge.json. This single pair does not establish end-to-end speedup or quality improvement. Paths have been normalized.

The per-arm tests.txt files include the initial --noconftest run and a baseline reproduction of the scheduling fixture failure. checks.txt records the pre-commit checks.
