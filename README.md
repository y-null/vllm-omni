# MiniCPM-o 4.5 Turn paired evaluation

Measured on 0f4942faead2873238c02f97fd2f8e19a2ee07fb. Base uses the CUDA Turn profile. Profile uses the C64 overlay. The sampled text is original. Input text equals the returned text in response.json. The separate streaming request uses the public checkpoint reference assets/HT_ref_audio.wav, four warmups, seed 0, max_tokens 512, TTS template, thinking disabled. PCM chunks are ordered, signed 16-bit little endian, mono 24 kHz. Concatenation equals each WAV payload. Times in the response are relative seconds.

Metrics by fresh run use phases 0 to 4 for C1, C16, C32, C64 and repeated C64. For the headline compare phase 3, averaged across starts. Timing columns labelled ms are milliseconds. Throughput is generated audio seconds per wall second. Continuity counts tolerate up to 100 ms simulated underrun. Detailed phase records contain only [audio latency seconds, audio duration seconds, first packet seconds]. Mean of latency/duration gives audio RTF. The first base run has aggregate records only.

Base run 2 and profile run 3 supply the paired speech metrics in quality.json, aligned by utterance before removing identifiers. Each row contains baseline WER, SIM, UTMOS followed by candidate WER, SIM, UTMOS. WER is a fraction. No source dataset utterances, reference recordings, absolute times, request identifiers or host details are included.
