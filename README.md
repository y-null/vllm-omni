# MiniCPM-o 4.5 single-card native duplex serving evidence

The paired smoke compares three opt-in paths disabled and enabled for two
ordered Omni-DuplexEval Soundtrack OCR clips on the same Ascend 910B1 card.
The release commit and image, dataset and judge revisions, exact IDs, inputs,
run timing, and route markers are recorded in the archive. The model audio
and transcripts are generated benchmark outputs.

Each arm contains raw serving metrics, the returned transcripts, per-response
24 kHz PCM WAV files, original chunk byte counts, client text and audio event
timestamps, terminal events, and the pinned judge scores. The experiment
uses one service. It includes a benchmark-only phase switch and file capture
instrumentation. Neither is in the PR.

To reproduce the pair, check out the commit in the manifest, extract the
archive, and apply the benchmark instrumentation patch. Resolve the
`$WORK`, `$MEDIA_DIR`, and `$PARQUET_DIR` placeholders in the JSON files.
`$WORK` contains the deploy config and input manifest at the paths named by
`perf.json`. The dataset revision and SHA-256 values in the manifest identify
the source media. Set `MINICPMO_PR_GATE` to a single-byte file initialized to
`0` and expose it to the benchmark and serving workers. Run the two C2
benchmark rows with the matching deploy config.

```bash
python -m pytest -o addopts='' -sv tests/dfx/perf/scripts/run_benchmark.py \
  --test-config-file "$WORK/perf.json" --run-level full_model \
  -m "full_model and npu and A3 and omni and cards_1"
```

The separate question-audio warmup row failed dataset parsing before serving
a request. The two measured rows passed, and the emitted frames and terminal
events were verified for every audible response. The timing includes eligible
first-use work and is not a steady-state or 66-case estimate.

## Shipped default deployment smoke

`default-deploy-smoke.zip` records separate C2 and C8 Soundtrack smoke cases
with the standard single-card Ascend deployment. Both cases use the shipped
YAML and its inherited base. The server sets the session cap to eight and
enables statistics. No feature flags are overridden. The client records PCM
and terminal events.

The manifest binds the measurements to their source revision and identifies
the final follow-up revision tested with the graph capability and eager
guards. The standard smoke deployment runs both affected stages with
`enforce_eager: false`. The resolvable deployment flags and its active
per-device graph APIs use the same enabled branch with the guards.

The raw timing and audio from these small smoke cases describe successful
default serving. They do not compare default latency to a matched baseline.
The earlier pair archive contains the baseline and enabled C2 measurement.
