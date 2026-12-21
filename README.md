# Qwen3-Omni generated speech, PR #12611

Two L20X GPUs, TP1 Thinker, eager DFlash, Daily-Omni pilot at concurrency 4. Each WAV contains generated audio only. Warmup and source media are excluded. Each JSON contains returned text, normalized reference and Whisper transcript, PCM and file hashes, and edit counts. The original scorer retained only the normalized Whisper transcript used for scoring.

Whisper small (openai-whisper 20250625, English, temperature 0, condition_on_previous_text=False), EnglishTextNormalizer on both sides. Run python verify.py with jiwer 4.0.0 to check audio hashes and recompute WER.

base 21e847b75a8c1ec4969920f6e0d20e495b93270d

head b58c78becd6212cf10e36980fd37dddfee93345d

| Sample | Base WER | Head WER | Base WAV | Head WAV |
|---|---:|---:|---|---|
| 04xLK7R5wNA | [89.51%](base/04xLK7R5wNA.json) | [3.08%](head/04xLK7R5wNA.json) | [audio](base/04xLK7R5wNA.wav) | [audio](head/04xLK7R5wNA.wav) |
| 0AkRWunFZPk | [73.08%](base/0AkRWunFZPk.json) | [0.00%](head/0AkRWunFZPk.json) | [audio](base/0AkRWunFZPk.wav) | [audio](head/0AkRWunFZPk.wav) |
| 0crG6jzAUpE | [62.03%](base/0crG6jzAUpE.json) | [2.27%](head/0crG6jzAUpE.json) | [audio](base/0crG6jzAUpE.wav) | [audio](head/0crG6jzAUpE.wav) |
| 3Ev_k__U3Io | [72.14%](base/3Ev_k__U3Io.json) | [0.72%](head/3Ev_k__U3Io.json) | [audio](base/3Ev_k__U3Io.wav) | [audio](head/3Ev_k__U3Io.wav) |
| 3RZlNwEv3XI | [65.87%](base/3RZlNwEv3XI.json) | [0.00%](head/3RZlNwEv3XI.json) | [audio](base/3RZlNwEv3XI.wav) | [audio](head/3RZlNwEv3XI.wav) |
| 3m29MQ-qPfg | [62.90%](base/3m29MQ-qPfg.json) | [0.00%](head/3m29MQ-qPfg.json) | [audio](base/3m29MQ-qPfg.wav) | [audio](head/3m29MQ-qPfg.wav) |
| 4V6G0qYVoBg | [60.76%](base/4V6G0qYVoBg.json) | [0.63%](head/4V6G0qYVoBg.json) | [audio](base/4V6G0qYVoBg.wav) | [audio](head/4V6G0qYVoBg.wav) |
| FYqSATdr62Q | [74.91%](base/FYqSATdr62Q.json) | [0.71%](head/FYqSATdr62Q.json) | [audio](base/FYqSATdr62Q.wav) | [audio](head/FYqSATdr62Q.wav) |
| Fibq4aA-GVc | [71.43%](base/Fibq4aA-GVc.json) | [0.00%](head/Fibq4aA-GVc.json) | [audio](base/Fibq4aA-GVc.wav) | [audio](head/Fibq4aA-GVc.wav) |
| HeEyJo838PA | [64.88%](base/HeEyJo838PA.json) | [0.00%](head/HeEyJo838PA.json) | [audio](base/HeEyJo838PA.wav) | [audio](head/HeEyJo838PA.wav) |
| OCTekmo_szs | [71.70%](base/OCTekmo_szs.json) | [1.92%](head/OCTekmo_szs.json) | [audio](base/OCTekmo_szs.wav) | [audio](head/OCTekmo_szs.wav) |
| Pf1hNFndi60 | [61.05%](base/Pf1hNFndi60.json) | [0.55%](head/Pf1hNFndi60.json) | [audio](base/Pf1hNFndi60.wav) | [audio](head/Pf1hNFndi60.wav) |
| S1nUMsPC1-0 | [65.96%](base/S1nUMsPC1-0.json) | [1.97%](head/S1nUMsPC1-0.json) | [audio](base/S1nUMsPC1-0.wav) | [audio](head/S1nUMsPC1-0.wav) |
| SB4NLADmT_k | [69.83%](base/SB4NLADmT_k.json) | [2.45%](head/SB4NLADmT_k.json) | [audio](base/SB4NLADmT_k.wav) | [audio](head/SB4NLADmT_k.wav) |
| SRqr72NAIP8 | [74.83%](base/SRqr72NAIP8.json) | [1.20%](head/SRqr72NAIP8.json) | [audio](base/SRqr72NAIP8.wav) | [audio](head/SRqr72NAIP8.wav) |
| ZIptSTddEco | [73.10%](base/ZIptSTddEco.json) | [2.44%](head/ZIptSTddEco.json) | [audio](base/ZIptSTddEco.wav) | [audio](head/ZIptSTddEco.wav) |
