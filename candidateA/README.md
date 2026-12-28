# MiniCPM-o 4.5 candidate A evaluation

Run python audit.py in this directory. The parent directory contains the original comparison, with its own control.

This directory contains a separate paired run on Ascend 910B1 device 0, vLLM Ascend 0.35.0. Control is 7696ef585. The candidate is the experimental implementation based on e3ea9f63c with ten Whisper slots, separate Q/K/V projections and SDPA in eight captured shapes. The final PR adds the configuration guard, restores the disabled path and removes unused experimental workspace bookkeeping. The full run predates that integration.

Both arms used BF16 with W8A8 disabled, admission 16, PR_correction at C8 with response aggregation, no shuffle, separate warmup 74 and 76–82. Dataset Hothan/Omni-DuplexEval de63329f76daa5e0c604363ef6a2c383dfba45f6. Protocol ca3c122b4d4bf67afd6b18ea5e724b4561bdde48 with Qwen2.5-VL-7B-Instruct, video_url at 2 fps. The client patch for recording received audio is in the parent protocol folder.

Control vs candidate: mean Busy RTF 1.8802 vs 1.0677, fixed control lengths 1.2156 for the candidate, 57 vs 56 official successes. The judge credited ID 50 although the answer still describes a lady. Scores are unadjusted. The WAV checks establish delivery and duration, not perceptual equivalence.
