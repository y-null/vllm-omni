# Reproducing the MiniCPM-o 4.5 duplex benchmark on Ascend 910B1

What it takes to run `test_minicpmo_4_5_omni_duplex_eval` on a 910B1 host from a
stock `vllm-ascend` image. Every step below was needed; each one was a blocker
that stopped the server before it reached READY.

## 1. Imaging and mounts

The stock image is `quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler`. It ships
the Ascend runtime but none of the omni benchmark dependencies, and it mounts
only a workspace volume, so the model and dataset have to be mounted explicitly:

```bash
docker run -d --name <name> \
  --ipc=private --privileged --net=host \
  --device=/dev/davinci0 ... --device=/dev/davinci7 \
  --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /dataset/home/<user>:/workspace \
  -v /dataset/models:/models \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler \
  /bin/bash -c 'tail -f /dev/null'
```

`/dataset/models` holds both `MiniCPM-o-4_5` and `omni-duplex-eval`. Without it
the dataset load fails with `FileNotFoundError` on the parquet path.

## 2. Python dependencies

Installed in this order; the omni entrypoints fail fast on each missing one:

```bash
pip install aenum prettytable omegaconf hyperpyyaml janus diffusers onnxruntime
pip install -i <mirror> pyarrow datasets
```

`pyarrow` is a hard dependency of `datasets` (which reads the eval parquet) and
is 51.8 MB on aarch64; from the default index it stalled repeatedly, so a mirror
is worth setting. `onnxruntime` is imported by the `step_audio2` path that
stage 2 pulls in.

## 3. The `acl` module

`import torch_npu` alone is not enough — `vllm_ascend` imports `acl`, which lives
under the CANN Python packages:

```bash
export PYTHONPATH="/workspace/<repo>:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages"
```

Without it the failure surfaces as a misleading worker-resolution error:

```
RuntimeError: Orchestrator initialization failed:
  Unable to resolve worker_cls
  'vllm_omni.platforms.npu.worker.npu_ar_worker.NPUARWorker'
  for connector validation.
```

The class imports fine; the import inside it needs `acl`.

## 4. Startup timeouts

Three colocated stages on a 910B1 take longer to hand over than vLLM's default
five-minute window:

```
RuntimeError: Did not receive response from front-end process within 5 minutes
```

Set `VLLM_ENGINE_READY_TIMEOUT_S=3600` (and
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000`, which the Ascend platform asks for
because the HCCL operator timeout is 1836 s).

## 5. Memory budget for colocated stages

All three stages do fit on one 60 GiB card, but not at the base profile's
`stages.2.gpu_memory_utilization: 0.22`. The shipped eval test overrides it:

| key | value |
| --- | --- |
| `duplex_session.max_sessions` | 8 |
| `platforms.npu.stages.2.num_replicas` | 2 |
| `platforms.npu.stages.2.devices` | `"0,0"` |
| `platforms.npu.stages.2.gpu_memory_utilization` | 0.11 |

At 0.22 stage 2 exits before READY. The 0.11 budget is what lets Thinker's KV
pool, the Talker and both Code2Wav replicas coexist.

## 6. The static-kernel blacklist hook

`minicpmo_4_5_2device.yaml` sets `MINICPMO_TALKER_STATIC_EXCLUDED_OP:
ScatterPaKvCache`. On a `vllm_ascend` build that predates the hook, stage 1 dies
at import:

```
AttributeError: module 'vllm_ascend.compilation.compiler_interface'
  has no attribute '_set_static_kernel_blacklist'
  -> LLM stage-1 replica-0 exited before READY
```

Fixed in `vllm_omni/platforms/npu/worker/npu_omni_model_runner.py` by treating a
missing hook as "keep the stock blacklist" and warning, rather than failing the
stage.

## 7. Running it

Reservations go through `canhazgpu`, and the service must live inside the
reservation's lifetime — an immediately-returning launcher releases the NPUs and
the server is killed:

```bash
npu run --gpus 2 --wait 3h --timeout 3h --idle-timeout 0 -- bash -c '
  docker exec -e ASCEND_RT_VISIBLE_DEVICES="$ASCEND_RT_VISIBLE_DEVICES" <name> bash /tmp/inner.sh'
```

`--wait` bounds the queue wait (an unbounded wait reports `interrupted while
waiting in queue`), and `--idle-timeout 0` keeps a slow-loading server from being
reclaimed.

The benchmark itself is the shipped one:

```bash
python -m vllm.entrypoints.cli.main bench serve \
  --dataset-name omni-duplex-eval --dataset-path /models/omni-duplex-eval \
  --backend openai-realtime-duplex --endpoint /v1/realtime \
  --duplex-eval-split PR_correction --duplex-eval-mix question \
  --num-prompts 15 --max-concurrency 1        # C1; C8 uses 120 / 8
```
