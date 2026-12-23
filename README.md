# Nemotron VoiceChat duplex tool waits

Output-only evidence for vllm-project/vllm-omni#12855. Times are seconds relative to receipt of the function call. First audible means the first PCM packet above -50 dBFS RMS. Use packet times for latency. WAVs concatenate received PCM16 mono packets at 22,050 Hz without inserting network gaps. Each JSON records packet arrival times and sample counts in WAV order, transcript deltas, result send time, PCM SHA-256 and independent Whisper small transcription where available.

Single calls include up to 0.5 s before the call. Sequential calls each include 13 s from the call. The random-number tool returned 20. The second tool in the sequence converted 20 USD to 18 EUR. The no-ACK control intentionally waits silently. The baseline used a longer input recording, while the single-call checks isolate the first question. Compare pending speech rather than treating timings as a controlled speed benchmark.

|Revision|Case|Result sent (s)|First audible (s)|Outputs|
|---|---|---:|---:|---|
|87f39dc5f|wait-2s|2.016|6.809|[WAV](87f39dc5f/wait-2s.wav) · [JSON](87f39dc5f/wait-2s.json)|
|37f452628|wait-2s|2.016|0.887|[WAV](37f452628/wait-2s.wav) · [JSON](37f452628/wait-2s.json)|
|37f452628|repeat-2s|2.020|0.517|[WAV](37f452628/repeat-2s.wav) · [JSON](37f452628/repeat-2s.json)|
|37f452628|fast|0.495|0.547|[WAV](37f452628/fast.wav) · [JSON](37f452628/fast.json)|
|37f452628|long|6.004|0.594|[WAV](37f452628/long.wav) · [JSON](37f452628/long.json)|
|37f452628|no-ack|2.017|3.671|[WAV](37f452628/no-ack.wav) · [JSON](37f452628/no-ack.json)|
|37f452628|sequence-1|2.004|0.562|[WAV](37f452628/sequence-1.wav) · [JSON](37f452628/sequence-1.json)|
|37f452628|sequence-2|2.011|0.611|[WAV](37f452628/sequence-2.wav) · [JSON](37f452628/sequence-2.json)|
|c63adafe5|wait-2s|2.004|0.905|[WAV](c63adafe5/wait-2s.wav) · [JSON](c63adafe5/wait-2s.json)|
|c63adafe5|repeat-2s|2.020|0.497|[WAV](c63adafe5/repeat-2s.wav) · [JSON](c63adafe5/repeat-2s.json)|
|c63adafe5|fast|0.496|0.550|[WAV](c63adafe5/fast.wav) · [JSON](c63adafe5/fast.json)|
|c63adafe5|long|6.014|0.598|[WAV](c63adafe5/long.wav) · [JSON](c63adafe5/long.json)|
|c63adafe5|no-ack|2.022|3.655|[WAV](c63adafe5/no-ack.wav) · [JSON](c63adafe5/no-ack.json)|
|c63adafe5|sequence-1|2.002|0.621|[WAV](c63adafe5/sequence-1.wav) · [JSON](c63adafe5/sequence-1.json)|
|c63adafe5|sequence-2|2.005|0.551|[WAV](c63adafe5/sequence-2.wav) · [JSON](c63adafe5/sequence-2.json)|
