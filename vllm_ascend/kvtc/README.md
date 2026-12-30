# KV Cache Transform Coding on Ascend 910B

KVTC offloads reusable prefix blocks to CPU memory. It keeps selected blocks in BF16 and compresses the rest on the NPU. When a later request hits the CPU cache, the worker transfers fewer bytes and reconstructs the prefix before attention runs.

Start with the [installation, calibration and serving guide](../../docs/source/user_guide/feature_guide/kvtc.md). It covers the V2 runner, hardware and model requirements, a complete Qwen3 example and all connector options.

## Choose a mode

All three modes use `AscendKVTCOffloadConnector` from `vllm_ascend.kvtc.kvtc_offload_connector` with `kv_role="kv_both"`. Put the settings below in `kv_connector_extra_config`.

| Mode | `kcr` and `vcr` | `kvtc_quantization` | Required artifact | Use |
| --- | --- | --- | --- | --- |
| Raw BF16 | Both 0 | `false` | None | Collect samples or check a lossless restore |
| PCA | Both ≥ 1 | `false` | Per-rank means and bases | Keep a smaller set of BF16 components |
| PCA and grouped quantization | Positive integers | `true` | Means, bases and matching group schemas | Retain more features at a given storage budget |

For compressed modes, pass the checkpoint as `svd_path`. The two targets can differ. The quantized targets already include quantization metadata. A target of 16 does not imply a 16-fold reduction in total transfer size because protected blocks still travel in BF16.

## How a prefix is stored and restored

1. The [scheduler](manager.py) finds complete blocks and allocates raw or compressed CPU slots. The pools have separate eviction queues and share one byte budget. The scheduler pins referenced blocks while transfers are in flight.
2. The [V2 allocator](../worker/v2/attn_utils.py) requests contiguous K and V components for KVTC. The [worker](worker.py) validates the views before registering them with the operators. It rejects layouts that would need a hidden copy.
3. On store, the [Ascend C operators](../../csrc/kvtc.cpp) gather layer data and undo RoPE on keys. The worker projects centered features onto per-rank PCA bases. The optional [codec](quantization.py) groups coefficients by width and type. Batched DMA writes the resulting payload to pinned CPU memory.
4. On load, two staging buffers let DMA overlap with reconstruction. Events prevent reuse while a previous batch is still being consumed. The worker decodes coefficients, reconstructs keys and values, applies forward RoPE and restores the destination blocks. Raw blocks bypass the transforms.
5. The scheduler waits for the required rank completions. A protected trailing block available only in compressed form ends the usable hit. The remaining suffix is recomputed.

The [Triton codec](../ops/triton/docs/kvtc_codec.md) is optional. Eligible layouts undergo a local parity check with the native grouped codec during worker initialization. The `kvtc_share_pca_basis` option is also opt-in. Reusing the transposed reconstruction matrix saved 133–135 MiB per TP rank in a separate Qwen3 16× experiment. The change in matrix layout can affect rounding.

## Reference measurements

These measurements come from a development build before the upstream rebase (`a108a377a`, vLLM `15ed2a49b`). They describe one Qwen3-30B-A3B-Instruct checkpoint on two Ascend 910B3 NPUs, TP 2, colocated prefill and decode, BF16 and eager execution. The context limit was 262,144 tokens, with 4,096-token prefill chunks and 128-token blocks. Each rank had a 48 GiB CPU cache budget. KVTC used a 12.5% raw quota, one sink block, one trailing block, batches of 32 blocks and separate PCA matrices.

### Full CPU hits and answer quality

Time to first token (TTFT) is in milliseconds for one request with the indicated reusable prefix, one extra input token and 16 output tokens. The 32,768-token column is the median of three trials. The 261,632-token column is a single observation. Payload is the sum across both ranks for the longer prefix.

| Mode | TTFT at 32,768 | TTFT at 261,632 | Payload (MiB) | Retrieval targets found | LongBench F1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native CPU offload | 383.8 | 1,679.1 | 24,528 | 92/92 | 42.7 |
| KVTC raw | 355.5 | 1,379.7 | 24,528 | 92/92 | 42.7 |
| PCA 16× | 232.0 | 449.3 | 2,264.25 | 78/92 | 23.8 |
| Quantized 8× | 276.7 | 740.7 | 3,748.5 | 92/92 | 34.8 |
| Quantized 16× | 260.5 | 599.0 | 2,264.25 | 90/92 | 36.4 |
| Quantized 32× | 244.2 | 495.6 | 1,522.125 | 87/92 | 26.5 |

Native CPU offload used vLLM's `OffloadingConnector`. The test populated the prefix, reset only the device prefix cache and checked the number of loaded blocks on both ranks. A separate cold run without offload recovered 92/92 targets and scored 41.6% F1.

Retrieval counted seven-digit identifiers found anywhere in the output across 23 single-target and 23 three-target prompts. Quantized 16× recovered all single targets and 67 of 69 multi-target identifiers. The two misses came from one length-limited response at 261,632 tokens. LongBench used normalized token F1 on 16 sampled questions from the HotpotQA, 2WikiMultihopQA and MuSiQue datasets. These small samples are useful for catching regressions. Validate quality on your own evaluation set.

### When compression helps

For the longest full CPU hit, quantized 16× reduced transferred bytes by 10.83× and TTFT by 2.80× relative to native offload. Time per subsequent output token increased from 179.2 to 195.3 ms. The benefit depends on how much new prefill and decoding the request needs.

| Cache state at 261,632 tokens | Native TTFT (s) | Quantized 16× TTFT (s) |
| --- | ---: | ---: |
| Cold | 147.585 | 148.291 |
| 50% CPU hit | 116.043 | 115.771 |
| 90% CPU hit | 32.901 | 32.089 |
| Full CPU hit | 1.679 | 0.599 |
| Full NPU hit | 0.279 | 0.280 |

For retrieval-sensitive workloads, start by evaluating 8×. For a transfer-bound workload, compare 16× against raw offload with both full and partial hits. In this sample all compressed settings lost LongBench F1 relative to raw.

## Run the regression tests

From the repository root, run the CPU tests with the matching vLLM dependency and test requirements installed.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/kvtc tests/ut/worker/test_attn_utils_v2.py \
  tests/ut/worker/test_model_runner_v2.py tests/ut/worker/test_model_runner_v2_kv_cache.py
```

On an A2 host with the native operators built and Triton installed, run both single-card suites.

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python -m pytest -q -rs \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_kvtc_ops.py \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_kvtc_codec.py
```

For end-to-end testing, follow [Verifying the Feature](../../docs/source/user_guide/feature_guide/kvtc.md#verifying-the-feature). Check cold, device-hit and CPU-hit cases separately. Use the same prompts, sampling settings, batch sizes and CPU budgets for each connector. Count restored blocks on every rank and exclude cache resets from timed intervals.
