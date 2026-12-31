# Turn regression on 2b1b29065a9f

Two Ascend 910C devices, DP=1, BF16, MRv2, 40960 context, prefix cache enabled, 12 GiB Thinker KV, Ngram 15, K-step and five CFM steps. Same benchmark counter instrumentation and output capture in both arms. All pairs in these files are ordered FULL_DECODE_ONLY then aligned FULL.

Each arm ran Seed-TTS EN C1 once with two warmups excluded and 32 measured samples. All completed. Mean TTFT was 58.67 vs 43.80 ms and mean RTF was 0.09338 vs 0.09076. These are regression observations, not evidence about distributed performance or alignment alone.

audio.json compares each complete generated waveform after removing the WAV header. Frames are mono 24 kHz signed 16-bit samples. PCM cosine is the normalized dot product without time alignment. Both arms generated 131.56 seconds. All texts and lengths matched. No waveform was byte-identical. Waveform similarity is not a perceptual quality test. Samples 0, 1 and 5 are included per arm.

kv.json covers the 352-token prime and 12 subsequent text requests sharing 256 cached tokens with a concurrent decoding peer. Each suffix wrote 96 rows. We gathered the target rows using layer slot mappings and compared live writes and hidden states exactly across arms. This excludes peer KV and rereads of old cached pages.

Both arms ran a repeated-word long-context probe with 39680 cached tokens and 102 new tokens alongside decode. Both dispatched eagerly and failed to copy the requested number. Both correctly copied the following short request. An additional FULL check used natural-language records with 39680 cached tokens and 76 new tokens alongside one decode token. It ran eagerly and returned 736529, matching an isolated uncached request.
