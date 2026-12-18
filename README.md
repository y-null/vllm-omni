# Venus voice-only verification for vllm-project/vllm-omni #12311

Each row links to the session summary, event trace, directory of answer WAVs and transcripts, and matching server replay lines. All user turns were spoken. The basic condition requires both results in a logged replay before the question, the first audit code absent from prior answers, exact recall with non-silent audio and no third call. The check uses output transcripts, without independent ASR.

The six pairs used the same recordings and matching random audit codes in separate sessions served by the same backend. Before and after identify client configurations from cbc176074 and 3ca3513eb. The server code did not change between those revisions. Two baseline sessions stopped before media input. The remaining four reached replay but timed out at recall. The 3ca3513eb basic sessions passed 6/6 paired and 3/3 direct. Window-off passed 1/3 separately. The final review18 row is an additional run with the e1b2b809b Venus changes, excluded from the original rates.

The traces omit binary deltas as recorded by the test. Local model paths have been replaced with the model name. Server files are filtered to this session's replay messages, with logging prefixes removed. Empty files mean no replay. WAVs are the generated model replies. A missing WAV means that the expected response was never collected.

| Session | Code | Calls | Video frames | Two-frame replays before recall | Outcome | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| [control1](control1/result.json) | 642019 | 2 | 135 | 0 | PASS | [trace](control1/events.jsonl) · [audio](control1/) · [log](control1/server.log) |
| [control2](control2/result.json) | 813110 | 2 | 135 | 0 | E   AssertionError: recall: timed out waiting for spoken response | [trace](control2/events.jsonl) · [audio](control2/) · [log](control2/server.log) |
| [control3](control3/result.json) | 659121 | 2 | 135 | 0 | E   AssertionError: recall: timed out waiting for spoken response | [trace](control3/events.jsonl) · [audio](control3/) · [log](control3/server.log) |
| [direct1](direct1/result.json) | 658231 | 2 | 135 | 7 | PASS | [trace](direct1/events.jsonl) · [audio](direct1/) · [log](direct1/server.log) |
| [direct2](direct2/result.json) | 783704 | 2 | 135 | 7 | PASS | [trace](direct2/events.jsonl) · [audio](direct2/) · [log](direct2/server.log) |
| [direct3](direct3/result.json) | 343897 | 2 | 135 | 7 | PASS | [trace](direct3/events.jsonl) · [audio](direct3/) · [log](direct3/server.log) |
| [verify-0-after](verify-0-after/result.json) | 735188 | 2 | 135 | 7 | PASS | [trace](verify-0-after/events.jsonl) · [audio](verify-0-after/) · [log](verify-0-after/server.log) |
| [verify-0-before](verify-0-before/result.json) | 735188 | 1 | 0 | 0 | widget: timed out waiting for tool admission | [trace](verify-0-before/events.jsonl) · [audio](verify-0-before/) · [log](verify-0-before/server.log) |
| [verify-1-after](verify-1-after/result.json) | 787593 | 2 | 135 | 7 | PASS | [trace](verify-1-after/events.jsonl) · [audio](verify-1-after/) · [log](verify-1-after/server.log) |
| [verify-1-before](verify-1-before/result.json) | 787593 | 1 | 0 | 0 | widget: timed out waiting for tool admission | [trace](verify-1-before/events.jsonl) · [audio](verify-1-before/) · [log](verify-1-before/server.log) |
| [verify-2-after](verify-2-after/result.json) | 406061 | 2 | 135 | 7 | PASS | [trace](verify-2-after/events.jsonl) · [audio](verify-2-after/) · [log](verify-2-after/server.log) |
| [verify-2-before](verify-2-before/result.json) | 406061 | 2 | 135 | 7 | recall: timed out waiting for spoken response | [trace](verify-2-before/events.jsonl) · [audio](verify-2-before/) · [log](verify-2-before/server.log) |
| [verify-3-after](verify-3-after/result.json) | 748383 | 2 | 135 | 7 | PASS | [trace](verify-3-after/events.jsonl) · [audio](verify-3-after/) · [log](verify-3-after/server.log) |
| [verify-3-before](verify-3-before/result.json) | 748383 | 2 | 135 | 7 | recall: timed out waiting for spoken response | [trace](verify-3-before/events.jsonl) · [audio](verify-3-before/) · [log](verify-3-before/server.log) |
| [verify-4-after](verify-4-after/result.json) | 687882 | 2 | 135 | 7 | PASS | [trace](verify-4-after/events.jsonl) · [audio](verify-4-after/) · [log](verify-4-after/server.log) |
| [verify-4-before](verify-4-before/result.json) | 687882 | 2 | 135 | 7 | recall: timed out waiting for spoken response | [trace](verify-4-before/events.jsonl) · [audio](verify-4-before/) · [log](verify-4-before/server.log) |
| [verify-5-after](verify-5-after/result.json) | 164224 | 2 | 135 | 7 | PASS | [trace](verify-5-after/events.jsonl) · [audio](verify-5-after/) · [log](verify-5-after/server.log) |
| [verify-5-before](verify-5-before/result.json) | 164224 | 2 | 135 | 7 | recall: timed out waiting for spoken response | [trace](verify-5-before/events.jsonl) · [audio](verify-5-before/) · [log](verify-5-before/server.log) |
| [review18](review18/result.json) | 542001 | 2 | 135 | 7 | PASS | [trace](review18/events.jsonl) · [audio](review18/) · [log](review18/server.log) |
