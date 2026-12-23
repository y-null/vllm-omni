# Duplex speech validation for vllm-project/vllm-omni PR 12849

[Original device report](https://github.com/vllm-project/vllm-omni/pull/12849#discussion_r5030779579) · [per-request table](records.csv) · [structured text and metrics](records.jsonl)

These records describe the historical Ascend 910B1 measurements on e34b274afb90936cd1d8887b3d78f1c2710116c6 with measurement hooks. They predate the mixed-dispatch changes in 7dfa15574. Only generated text and metrics are shared. Neither source media nor generated recordings are included. The listening notes below cannot be independently verified from transcripts alone.

## Free-running paired results

Omni-DuplexEval PR_correction, question audio and video, Thinker/Talker temperatures 0.2/0.5, seed and tts_local_seed 42. Two warm-ups excluded. One OFF run followed by one ON run per model. The 32 MiniCPM-o IDs are a selected stress cohort of 28 previously retried IDs and four controls. They do not establish general C32 reliability.

| Model | Sessions per arm | Timeout OFF / ON | Text correct OFF / ON | ASR WER OFF / ON | Matched pairs | First audio P50 ms OFF / ON | Client RTF OFF / ON | Busy RTF OFF / ON |
|---|---:|---|---|---|---:|---|---|---|
| MiniCPM-o 4.5 DSpark K7 C32 | 32 | 0 / 0 | 22 / 20 | 0.96% / 1.35% | 14 | 10920.08 / 6686.19 | 8.0329 / 6.1615 | 17.1513 / 10.8037 |
| Qwen3-Omni DFlash K4 C8 | 8 | 0 / 0 | 7 / 7 | 0.95% / 0.93% | 8 | 1333.35 / 1306.90 | 1.2935 / 1.1342 | 1.1580 / 1.0443 |

Filter run=paired. Join OFF and ON by model and ID. Use only rows with match=matched on both sides for timing medians. The listen label excludes a question commit from timing even if speech occurred elsewhere in the session. TTFP measures question commit to first audio packet. Client RTF uses commit to last packet divided by speech duration. Busy RTF uses the union of server work intervals divided by speech duration. MiniCPM-o matched median audio duration changed from 5.46 to 7.44 seconds. RTF is sensitive to that difference.

Text scores use Qwen2.5-VL-7B-Instruct over all selected samples. The MiniCPM-o score changed from correct to incorrect on IDs 53, 82, 95 and 109, and the reverse on 69 and 100. No free-running OFF/OFF repeat is included. The cause of the score change remains open.

## Fixed-target C32 replay

Filter run=batch. IDs 53 and 122 each have 16 copies per arm in a single batch. These are repeated inputs, not independent rounds. The original ON target tokens were forced to examine speech downstream of the Thinker. Flattening the Talker input IDs yields a single sequence for each ID across all 32 copies.

- ID 53. Token 594 is present in the first handoff on both sides. Normalized ASR retained “she is” in 16/16 OFF and 15/16 ON. On listening to the original ON sample and repeat 1 ON, the contraction ending is hard to hear. It is audible in repeat 1 OFF.
- ID 122. The original ON recording contains a wo-like sound after “T-shirt”. ASR ends at “T-shirt” in all 32 replays. OFF repeat 2 and ON repeat 10 have audible tails, neither clearly reproducing the original extra syllable.

A downstream difference remains possible. The replay cannot isolate codec sampling, synthesis and ASR effects, or establish equivalence.

## Record fields

The two files contain the same 144 rows. CSV includes concatenated output text, normalized reference, ASR, text score where evaluated, packet count, output duration and matched metrics. JSONL also retains exact output text chunks, [drafted, accepted] counts per verification step, and replay Talker input segments as [token IDs, text]. An empty trace means no corresponding measurement. For rejection examples inspect MiniCPM-o ID 15 and Qwen ID 0 in the paired ON rows.

Prepared with Codex assistance.
