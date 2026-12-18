# JoyAI voice follow-up on PR 12311

[PR head 4f1f033f2](https://github.com/vllm-project/vllm-omni/commit/4f1f033f2a9b5d2ac7935de3976553afadbab9b4) · [Synthetic question WAV](question.wav) · [Whisper question transcript](question.whisper.json)

Two completed GPU sessions used the JoyAI ASR duplex profile, Qwen3-ASR-1.7B and Qwen3-TTS. The initial request and camera checkpoints followed the existing delegation scenario. Only the follow-up was voice-only. After the summary commit covering seven messages, the client sent 234720 bytes of 16 kHz mono PCM16 and committed the buffer without a new image or text. The question used Microsoft Zira Desktop. Both sessions had exactly one function call. The deliberate duplicate output rejection occurs before recall and is part of the existing scenario.

| Run | First tool audit number | Answer WAV | Events | Independent Whisper small decode |
| --- | --- | --- | --- | --- |
| [Unmodified](unmodified/result.json) | 232322 | [226560 PCM bytes](unmodified/answer.wav) | [163 rows](unmodified/events.jsonl) | [232322](unmodified/answer.whisper.json) |
| [Summary trace](summary-trace/result.json) | 409323 | [341760 PCM bytes](summary-trace/answer.wav) | [164 rows](summary-trace/events.jsonl) | [409323](summary-trace/answer.whisper.json) |

Each result file includes prior answers, the ASR transcript, output text and selected server logs. The trace run added one logging statement to print the summary at commit. It contains the product ID ZB-4471 but omits the audit number. The unmodified run logged summary coverage only. Both logged one historical tool record. Whisper used the answer WAV alone, English, temperature zero, no prompt. Event projections retain one row per server event in order and omit media payloads and deployment details. The follow-up flag marks the boundary before sending speech.

A cold start failed before serving a request due to a stale compiler cache handle. An initial diagnostic capture stopped early because it treated the earlier expected duplicate error as new. These were retried with isolated cache and follow-up-scoped error checks respectively. These two completed sessions are functional checks, not a reliability estimate.
