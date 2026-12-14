# DeepSeek V4 Flash W8A8 Ascend reproduction

This branch supports DeepSeek V4 Flash W8A8 and single-token speculative decoding on Ascend 910C.

## Pull

```bash
git clone --branch w8a8-dsv4-ascend --recurse-submodules git@github.com:InfiniTensor/InfiniLM.git
cd InfiniLM
```

## Environment

The saved run assumes the node245/pepe environment:

- 8 Ascend 910C devices
- CANN 9.1.0
- Python 3.12.13 and xmake
- Model at `/home/wuwei/models/Eco-Tech_DeepSeek-V4-Flash-w8a8-mtp`
- Custom transformer operators under `/vllm-workspace/vllm-ascend`

Override the model and dependency locations with `DSV4_MODEL_PATH`, `INFINI_ROOT`, and `INFINI_ASCEND_CUSTOM_OPAPI_ROOT`.

## Build

Run in the CANN container from the InfiniLM repository root. Use the pinned
InfiniRT and InfiniOps revisions together. The pinned host upload path uses
Ascend completion events and the packed proposer uses the single-draft operator.
Use a fresh install prefix when upgrading an older runtime.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export INFINI_ASCEND_CUSTOM_OPAPI_ROOT=${INFINI_ASCEND_CUSTOM_OPAPI_ROOT:-/vllm-workspace/vllm-ascend/csrc/build/_CPack_Packages/Linux/External/cann-ops-transformer-custom_linux-aarch64.run/packages/vendors/custom_transformer}
export ASCEND_CUSTOM_OPP_PATH="$INFINI_ASCEND_CUSTOM_OPAPI_ROOT${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
bash .tmp-dsv4/build_dsv4_stack.sh
bash .tmp-dsv4/build_infinilm_current.sh
```

## MTP serving

The Ascend 910C profile below runs one draft token with device graphs for both
verification and draft generation. The scheduler extends the KV cache as
requests progress and can preempt a request and recompute its prefix when a
cache group runs short of pages. Shared attention stores one BF16 KV copy per
layer. Set `INFINILM_DSV4_MTP_TIMING=1` to record phase timings.

With packed verification the auxiliary stream projects, normalizes, rotates
and scatters KV while the primary stream prepares queries. Ratio-4 attention
prepares indexer keys and queries on separate streams. After the key writes
finish, key selection runs in parallel with compression of the main KV cache.
The streams join before attention reads the selected rows.
The first layer sharing a rotary table populates it before
later layers can split across streams. Single-draft preparation applies the
acceptance mask and selects logits on device. Unset
`INFINILM_DSV4_MTP_FUSED_PREPARE` to use the individual operators.

For batched graph decode, the host prepares the page tables directly in
the replay input buffers. When each request has at most 512 complete
ratio-4 compression groups, all valid keys fit in the model's top-k.
The optional exhaustive plan sends their causal indices in position order.
The first verification row excludes any group completed by the next row.
Indexer state and keys still update on every step. When any row crosses
the threshold the entire batch resumes learned ranking. Because attention
reductions can use a different key order, greedy outputs may differ.
For a top-k of 512, length 2051 is eligible and length 2052 uses ranking.
The prefill path also accounts for each request's offset within a chunk.
Unset both `INFINILM_DSV4_EXHAUSTIVE_INDEX` and
`INFINILM_DSV4_EXHAUSTIVE_PREFILL` to retain the original ranking order.

The NZ path keeps the checkpoint unchanged. It uses BF16 for a scale tensor
only when every FP32 value is finite and has zero low 16 bits. Otherwise it
keeps the original precision. This check runs at weight loading time.

For Ascend, set `INFINILM_ASCEND_PARAMETER_BLOCKS=1` before model loading
to pack parameters of 64 KiB through 8 MiB into 128 MiB blocks on each rank.
Each slice has a 512-byte aligned address and retains its block until the
last slice is released. The checkpoint bytes, activation precision and KV
cache dtype stay unchanged. This works with or without MTP. Unset the
variable to restore individual allocations if HBM is tight. Even a partially
used block reserves the full 128 MiB. The optional Xmake target
`test_ascend_parameter_blocks` checks the layout and ownership on one
visible Ascend device with the variable set. Include
`$INFINI_ASCEND_CUSTOM_OPAPI_ROOT/op_api/lib` and the InfiniCore
installation's `lib` directory in `LD_LIBRARY_PATH` when linking and running
this test so the linker can resolve the custom Ascend operators.

Set `INFINIOPS_ASCEND_HUGE_WORKSPACE=1` before server startup to let
Ascend allocate operator workspaces with `ACL_MEM_MALLOC_HUGE_FIRST`.
The runtime may use normal pages when huge pages are unavailable. The flag
applies to new and growing per-stream workspaces. It leaves graph addresses
valid and preserves the checkpoint, activation types and KV cache precision.
Unset it and restart to restore the normal-page policy.

Set `INFINIRT_ASCEND_POOL_SLABS=1` before creating Ascend pools to group
size-class buffers up to 1 MiB into 32 MiB slabs. Each allocation keeps
its existing size class and a 512-byte guard. A slab stays resident until
its last slice is released, including any graph capture leases. A failed
slab allocation falls back to a single buffer. Leave this option unset
for individual allocations when memory is tight. This setting does not
change model weights or the KV cache format.

With split Q and KV projection enabled, set
`INFINILM_DSV4_PARALLEL_COMPRESSOR=1` to record the compressed KV update
on a third Ascend stream for eligible packed decode and verification graphs.
The projections and compressor read the same input. The primary stream waits
for both cache writes before attention. Ratio-4 layers with exhaustive
indices keep the existing two-stream schedule. Unset the variable to disable
the third stream.

From the repository root, activate the CANN environment and set
`INFINI_ASCEND_CUSTOM_OPAPI_ROOT` to the custom transformer operator installation.
The example selects physical chips 8–15 and the corresponding CPUs on node245.
A 2,048-token step budget and 1,056 persistent blocks cover the 16-way
4,096-input / 4,096-output run. The compressor retains only a sliding window
of FP32 states, so its separate pool needs 192 base blocks. Each
32-token base block holds four eight-token state pages at ratio 4 and one
32-token state page at ratio 128. Compared with two-token and eight-token
state pages, this cuts both state table widths by a factor of four at the
same FP32 capacity. Set the state page sizes before starting the scheduler
and capturing graphs. For a constrained-cache regression,
unset `INFINILM_DSV4_STATE_BLOCKS` and set both step and chunk sizes to 1,024
with 544 persistent blocks.

```bash
export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15
export INFINILM_BIND_RANK_THREADS=1 INFINILM_RANK_CPU_OFFSET=320
export HCCL_OP_EXPANSION_MODE=AIV HCCL_DETERMINISTIC=strict
export INFINILM_ASCEND_PARAMETER_BLOCKS=1
export INFINIRT_ASCEND_POOL_SLABS=1
export INFINIOPS_ASCEND_HUGE_WORKSPACE=1
export INFINILM_DECODE_GRAPH_BATCHES=1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16
export INFINILM_REQUIRE_DEVICE_GRAPH=1 INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST=264
export INFINILM_MAX_NUM_BATCHED_TOKENS=2048 INFINILM_DYNAMIC_SINGLE_PREFILL_MIN_TOKENS=0
export INFINILM_DSV4_PACK_CHUNKED_PREFILL=1 INFINILM_DSV4_PER_REQUEST_DECODE_QLI=1
export INFINILM_DSV4_DIRECT_HOST_DECODE=1 INFINILM_DSV4_EXHAUSTIVE_INDEX=1
export INFINILM_DSV4_EXHAUSTIVE_PREFILL=1
export INFINILM_MTP_MAX_BATCH=17 INFINILM_MTP_MIN_OUTPUT_TOKENS=1
export INFINILM_DSV4_MTP_PIPELINE=1 INFINILM_DSV4_MTP_PRIME_PREFILL=1
export INFINILM_DSV4_MTP_PACKED_VERIFY=1 INFINILM_DSV4_MTP_VERIFY_GRAPH=1
export INFINILM_DSV4_MTP_DEVICE_PROPOSAL=1 INFINILM_DSV4_MTP_DRAFT_GRAPH=1
export INFINILM_DSV4_MTP_LARGE_BATCH_GRAPH=1 INFINILM_DSV4_MTP_SAFE_SLOT_SCATTER=1
export INFINILM_DSV4_MTP_SELECTED_DRAFT_LOGITS=1 INFINILM_DSV4_MTP_TP_HEAD=1
export INFINILM_DSV4_MTP_FINISH_IN_PIPELINE=1 INFINILM_DSV4_MTP_PACKED_DRAFT=1
export INFINILM_DSV4_DIRECT_HOST_VERIFY=1 INFINILM_DSV4_PINNED_VERIFY_INPUTS=1
export INFINILM_DSV4_QUEUE_VERIFY_UPLOAD=1 INFINILM_DSV4_STATE_BLOCKS=192
export INFINILM_DSV4_RAGGED_PREFILL_ROPE=1 INFINILM_DSV4_BATCH_METADATA_UPLOAD=1
export INFINILM_DSV4_BALANCED_PREFILL_QLI=1 INFINILM_DSV4_VLLM_INDEXER=1
export INFINILM_DSV4_INCREMENTAL_KV=1
export INFINILM_DSV4_STATE4_BLOCK_SIZE=8 INFINILM_DSV4_STATE128_BLOCK_SIZE=32
export INFINILM_DSV4_I8_WEIGHT_NZ=1 INFINILM_DSV4_FUSED_NORM_INT8=1
export INFINILM_DSV4_FLAT_HC_PRE=1 INFINILM_DSV4_TBMM_WO_A=1
export INFINILM_DSV4_SINGLE_PLANE_KV=1 INFINILM_DSV4_MLA_AUX_STREAM=1
export INFINILM_DSV4_MOE_CUMSUM_FUSION=1 INFINILM_DSV4_MOE_ROUTING_V3=1
export INFINILM_DSV4_SHARED_W13=1 INFINILM_DSV4_SHARED_CLAMPED_W8A8=1
export INFINILM_DSV4_SHARED_AUX_STREAM=1
export INFINILM_DSV4_MTP_FUSED_PREPARE=1 INFINILM_DSV4_EXACT_NZ_SCALES=1
export INFINILM_DSV4_VERIFY_KV_STREAM=1 INFINILM_DSV4_INDEXER_AUX_STREAM=1
export INFINILM_DSV4_PARALLEL_COMPRESSOR=1
unset INFINILM_DSV4_FUSED_QKV_A

MODEL_PATH=${DSV4_MODEL_PATH:-/home/wuwei/models/Eco-Tech_DeepSeek-V4-Flash-w8a8-mtp}
export PYTHONPATH="$PWD/build/linux/arm64/release:$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$PWD/build/linux/arm64/release:${INFINI_ROOT:-$PWD/.infini-dsv4}/lib:$INFINI_ASCEND_CUSTOM_OPAPI_ROOT/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python python/infinilm/server/inference_server.py \
  --model "$MODEL_PATH" --device ascend --tp 8 --enable-graph \
  --enable-paged-attn --attn flash-attn --use-mla --num-draft-tokens 1 \
  --disable-prefix-caching --num-blocks 1056 --block-size 32 --max-batch-size 16 \
  --chunked-prefill-size 2048 --max-new-tokens 4096 --temperature 0 --top-k 1 --top-p 1 \
  --moe-ep-backend disabled --tool-call-parser deepseek_v4 --host 127.0.0.1 --port 18084
```

For ordinary decode, set `--num-draft-tokens 0` and unset
`INFINILM_DSV4_MTP_VERIFY_GRAPH` and `INFINILM_DSV4_MTP_DRAFT_GRAPH`
before launch. Keep `--enable-graph` and the cache and scheduling settings.

Use `vllm bench serve` with the OpenAI chat backend to compare end-to-end
latency and output throughput. Set both thinking switches explicitly. The two
default templates can differ by one token even when the prompt lengths match.
Run the same command with each server's URL and model ID. The five concurrency
and length pairs are (4, 1024), (4, 4096), (16, 128), (16, 1024), (16, 4096).
The example uses 16 requests with 1,024 input and 1,024 output tokens.

```bash
vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
  --base-url http://127.0.0.1:18084 --model "$(basename "$MODEL_PATH")" \
  --tokenizer "$MODEL_PATH" --dataset-name random \
  --random-input-len 1024 --random-output-len 1024 --random-range-ratio 0.0 \
  --num-prompts 16 --max-concurrency 16 --request-rate inf \
  --num-warmups 1 --ignore-eos --temperature 0 --top-k 1 --top-p 1 \
  --seed 0 --extra-body '{"chat_template_kwargs":{"enable_thinking":false,"thinking":false}}' \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 --save-result --save-detailed
```

Stop InfiniLM before starting vLLM on the same chips. In the vLLM
environment, use the same model path and custom transformer operators.

```bash
vllm serve "$MODEL_PATH" --host 127.0.0.1 --port 18083 --trust-remote-code \
  --max-model-len 8448 --tensor-parallel-size 8 --max-num-seqs 16 \
  --gpu-memory-utilization 0.92 --max-num-batched-tokens 2048 \
  --no-enable-prefix-caching --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

Change the benchmark URL to port 18083 and pass the full model path as
`--model`. Compare output tokens per second and mean, p50 and p99 E2EL.
Check zero failures, equal input counts, and the exact requested output length
for every response. Keep graph execution enabled on both engines. For runs
without MTP set `--num-draft-tokens=0` in InfiniLM and omit the speculative
configuration in vLLM.
