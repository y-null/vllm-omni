# MiniCPM-o 4.5 Turn paired evaluation

Measured using a baseline at 8c3e9953306e43025b1c23835399425ae8debdc0 and the candidate scheduler with the equivalent deployment overlay described in the PR. Base uses the original CUDA Turn profile. The sampled text is original. Input text equals the returned text in response.json. The separate streaming request uses the public checkpoint reference assets/HT_ref_audio.wav, four warmups, seed 0, max_tokens 512, TTS template, thinking disabled. PCM chunks are ordered, signed 16-bit little endian, mono 24 kHz. Concatenation equals each WAV payload. Times in the response are relative seconds.

Each metrics file lists C1, C16, C32, C64 and repeated C64, in order. Warmups were 4, 16, 32, 0 and 0. The repeated C64 phase includes quality scoring on base and candidate. The repeat directory contains an independent candidate restart without scoring. Throughput is audio seconds per wall second. Each phase file contains [audio latency seconds, audio duration seconds, first packet seconds]. Mean latency divided by duration per request, then averaged over requests, gives mean RTF.

The 1088 paired quality.json rows contain baseline WER, SIM, UTMOS followed by candidate WER, SIM, UTMOS. WER is a fraction. No private text, reference recordings, host details or request identifiers are included.
