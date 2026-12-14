# MiniCPM-o 4.5 Talker stop logits

Base c45f6fd3b862dcd6dbf39d3f7181e8c1c762dbdd. Candidate 806c6852fbc06e20f60d22cb086e7643a0dcf7ef.

Each directory has an original prompt, returned text, relative timing and finish fields in response.json, 23 ordered PCM chunks (mono 24 kHz signed 16-bit little endian), and final.wav. Concatenating the chunks reproduces the WAV data section. The public checkpoint's assets/HT_ref_audio.wav was used as the reference and is not redistributed. The example used four warmups, seed 0, streaming, max_tokens 512 and the TTS template with thinking disabled.

C1 and C64 JSON files contain only aggregate and per-request numeric data from a separate Seed-TTS EN benchmark. Latency divided by duration is per-request RTF. Underrun is in seconds. The benchmark inputs and reference voices are excluded. The audio sample is independent of these requests.

Run micro.py from an installation of the candidate to compare the exact original expression to the updated helper. micro.json contains 20 paired CUDA event measurements per row count, in microseconds per 25-frame graph replay averaged across 200 replays. The same stop masks are used in both graphs. This isolates the changed operation, not end-to-end inference.
