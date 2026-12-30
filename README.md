# MiniCPM-o 4.5 Turn | Ascend prefill evidence for vllm-omni #13357

## Same-revision ablation

Revision d8b8b604269489f305a633ba3675044733bbfaec, two Ascend 910C devices, BF16, MRv2, prefix cache on, 40960 context, 12 GiB Thinker KV, Ngram 15, K-step and five CFM steps. Seed-TTS EN, C1, 2 warmups excluded and 32 measured requests once per mode. Same 0.36.0 vLLM and vllm-ascend stack, counter instrumentation and stream logging in both runs. Only stage 0 cudagraph_mode changed. The contrast includes the alignment policy active in FULL. It does not isolate alignment within FULL.

|File in ablation/|Mode|Mean TTFT ms|P99 TTFT ms|First audio ms|Mean RTF|
|---|---|---:|---:|---:|---:|
|abdecode.json|FULL_DECODE_ONLY|53.77|59.85|219.30|0.09277|
|abfull.json|FULL|42.49|52.61|208.06|0.08975|

After timing, each server primed a 352-token text prompt and served 12 numeric copy requests sharing a 256-token cached prefix while another request decoded. kv.json reports paired results in decode-only, FULL order. For each target, select its live rows from scheduled counts and gather K and V via that layer's slot mapping. Compare inputs, positions, hidden states and both KV tensors with torch.equal. All 36 layers matched for the prime and every 96-row suffix. Nine batches scheduled 1+96 tokens (97 to 111), three 16+96 (112 to 112). All target replies matched numbers 631001 through 631012. This checks prime writes and new suffix writes, not a reread of every cached page or the peer's KV. No tensor dumps included.

## Earlier paired runs

paired/ contains 32f6da2 (base) and 76974c9 (candidate) records, same workload settings. C1/16/32 used 2/16/32 warmups then 32/256/512 measured requests in sequence, three runs each. C64 used 64 warmups then 1088 requests once per arm. Preserve outliers. Do not pool the ablation with these runs.

Numeric benchmark fields retain original units. TTFT measures the first streamed text delta and is available as aggregates only. requests contains zero-based sample index, measured latency, audio duration, first packet and subsequent packet gaps in seconds. Stage timestamps for C64 are relative to client send time, from Talker codec handoff and stage 2 output events. They include queueing and transport, not kernel-only time.

audio/ contains four paired generated mono 24 kHz PCM examples from C64. Match the file suffix to sample and returned_text in each C64 result. These are illustrative, not the full quality set. Source recordings, other text, machine identifiers, raw logs and absolute timestamps are excluded.
## Capture-budget revision f59e39d1

See controls/ for the three C1 runs on the same two Ascend 910C devices. The follow-up 80f0b680 changes only documentation and comments. Same settings as the d8b8b604 ablation above, two warmups excluded and 32 measured requests per arm. The client saved generated WAVs in all three runs. Run order was guarddecode, guardfull, guardplain. One run per arm.

|File stem|Thinker policy|Mean TTFT ms|P99 TTFT ms|First audio ms|Mean RTF|req/s|
|---|---|---:|---:|---:|---:|---:|
|guarddecode|FULL_DECODE_ONLY|56.43|60.19|219.51|0.09249|2.559|
|guardfull|FULL with alignment|43.00|52.39|209.15|0.09025|2.602|
|guardplain|FULL without alignment|44.28|55.81|209.57|0.09010|2.693|

For guardplain the test harness kept the 256 cap, skipped the shared-grid rewrite and returned an empty eager set from the alignment helper. This is a diagnostic control only. The paired text matched on 32/32 requests across all three arms. File suffixes 0, 1 and 5 identify the same measured requests in each JSON and WAV. Audio durations match the recorded metrics. This does not establish audio equivalence or statistical significance.
Each controls/*.json request includes returned_text_sha256, computed over the exact returned UTF-8 text without trimming or normalization. Compare the same zero-based sample index across all three files. The digests cover all 32 measured requests per arm and exclude warmups. They compare text only.
