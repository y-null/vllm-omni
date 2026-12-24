# WebSocket video text regression for #12929

Captured on main 9ce35a7b727a66964324e4c505dd296efb1d79d3 and fix a4bc2e1091e31f1fa0ec10b9159ddb7eb4fc81aa, in that order. Later PR commits only changed tests.

Each .jsonl records the assistant content in the prompt before generation, raw model text chunks (including empty final chunks), and the saved assistant history. Each .check row contains the target phrase, zero-based turn, corresponding server records, received response.text.delta list and response.text.done string. The summary counts turns with adjacent repeated chunks and turns with a delta mismatch.

Use Qwen/Qwen3-Omni-30B-A3B-Instruct with qwen3_omni_moe_thinking.yaml set to TP 1 and device 0. On /v1/video/chat/stream use text modality, streaming on, frame filtering disabled, temperature 0, seed 42, max_tokens 48, repetition_penalty 1. Send a blue 224x224 JPEG before each query. Start a fresh session per phrase in the .check file.

First query (replace PHRASE with the target verbatim)

    Copy exactly this sentence including any repetitions, without explanation or quotes: PHRASE

Second query

    Repeat your previous reply verbatim.

Compare nonempty raw chunks to the received list, their concatenation to final text and history, and first-turn history to the second prompt. Main has three affected first turns. The fix preserves all 44 nonempty chunks across eight turns.
