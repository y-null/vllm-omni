# Paired Ascend Daily-Omni validation at 3ae1f4c583c9f14180301e813d02755d1ab68d34

Both arms used Qwen3-Omni-30B-A3B-Instruct on vLLM 0.35.0, MRv2, Ascend 910B1, Thinker TP2, PIECEWISE and DFlash K=4. q0 is the framework grid, q1 the compact grid. YAML paths are placeholders. Each server had its own warmups and 16 pilot requests before testing 96 and 128 clips at respective concurrency 16 and 32. The smaller set is a subset of the larger one.

One revised multiple-choice question per video was selected with Python random.Random('42'+video_id).choice from concatenated QAs_revise*.json arrays. Full-duration video at 1 fps padded to 224x224, 16 kHz mono audio. Neither source media nor dataset files are included. The first option letter in the response determines correctness. The open-ended explanation is not scored for factual accuracy.

Run python verify.py with jiwer 4.0.0 from this directory to verify the 448 generated WAVs, per-request normalized edit counts, paired IDs, correct counts and throughput. The audio filename for each per_request.csv row is q{enabled}-main-speech-c{c}-{id}.wav. The ref column is normalized Thinker text, raw is Whisper small transcription, hyp is the normalized transcription. The tail and gap fields are trailing and longest consecutive deleted word counts in the alignment. These are screening metrics for omitted speech. No human listening score is implied.

The original client, ASR and analysis scripts document the method and require the experiment layout, including local media, dataset manifest, model and per-request files. Paired intervals use 10,000 within-concurrency request resamples. Single server runs do not capture across-run variation.
