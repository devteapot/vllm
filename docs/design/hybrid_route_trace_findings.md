# Hybrid MoE Route Trace Prototype Findings

This document records findings from the prototype branch that adds a
best-effort MoE route-trace side channel to disaggregated prefill/decode.

The target setup was:

- Prefill node: NVIDIA GB10 "Spark" host.
- Decode node: RTX 3090 host.
- Model used for the live smoke test:
  `allenai/OLMoE-1B-7B-0924-Instruct`.
- KV transport: LMCache PD over NIXL/UCX.
- Route-trace transport: a separate ZMQ PUSH/PULL TCP channel.

## Goal

The goal is to let the prefill node compute the real MoE routing decisions
while it is already running prefill, then stream those routing decisions to the
decode node in parallel with KV transfer. The decode node uses the early route
summary as a hint to prewarm its MoE expert cache before decode reaches the
corresponding layers.

Correctness must continue to come from normal vLLM execution and KV transfer.
The route trace is an optimization hint only: if it is missing, late, dropped,
or malformed, decode should still work with lower prefetch quality.

## Prototype Shape

The prototype adds `vllm.distributed.kv_transfer.kv_connector.v1.route_trace`
with these pieces:

- `RouteTraceSender`: producer-side async ZMQ PUSH sender.
- `RouteTraceReceiver`: consumer-side background ZMQ PULL receiver.
- `RouteTraceSummary`: per-transfer aggregation of expert frequencies by
  layer.
- `iter_route_trace_payloads`: compacts `(tokens, layers, top_k)` routed expert
  arrays into chunked msgpack payloads.

The producer is wired into the V1 scheduler. When
`--enable-return-routed-experts` is active and a request has
`kv_transfer_params.transfer_id` or
`kv_transfer_params.route_trace_transfer_id`, the scheduler enqueues route
chunks for that transfer.

The consumer is wired into the V1 GPU model runner. Before forward execution,
it looks for matching `kv_transfer_params` in request `extra_args`, pops a
complete route summary, and calls `prewarm()` on each MoE layer's
`CachedWeightProvider`.

The expert cache gained a `CachedWeightProvider.prewarm(expert_ids)` helper.
It intentionally uses the normal `prepare()` path so prewarming shares the same
copy path, slot mapping updates, and LRU accounting as a decode-time cache
miss.

The LMCache launcher example gained opt-in environment variables:

- `ENABLE_ROUTE_TRACE=1`
- `ROUTE_TRACE_HOST=<decoder_host>`
- `ROUTE_TRACE_PORT=<port>`
- `MOE_EXPERT_CACHE_SIZE=<slots>`

## Validation Performed

Local validation:

```bash
.venv/bin/pre-commit run ruff-check --files \
  vllm/distributed/kv_transfer/kv_connector/v1/route_trace.py \
  vllm/v1/core/sched/scheduler.py \
  vllm/v1/worker/gpu_model_runner.py \
  vllm/model_executor/layers/fused_moe/expert_weight_provider.py \
  tests/v1/kv_connector/unit/test_route_trace.py \
  tests/kernels/moe/test_expert_lru_cache.py

.venv/bin/pre-commit run ruff-format --files \
  vllm/distributed/kv_transfer/kv_connector/v1/route_trace.py \
  vllm/v1/core/sched/scheduler.py \
  vllm/v1/worker/gpu_model_runner.py \
  vllm/model_executor/layers/fused_moe/expert_weight_provider.py \
  tests/v1/kv_connector/unit/test_route_trace.py \
  tests/kernels/moe/test_expert_lru_cache.py

.venv/bin/python -m py_compile \
  vllm/distributed/kv_transfer/kv_connector/v1/route_trace.py \
  vllm/v1/core/sched/scheduler.py \
  vllm/v1/worker/gpu_model_runner.py \
  vllm/model_executor/layers/fused_moe/expert_weight_provider.py

git diff --check
```

These checks passed locally.

The full local route-trace pytest file did not start in the local macOS
environment because the local editable vLLM test environment was missing
runtime dependencies such as `openai_harmony`. The same tests were run on the
target Linux GPU hosts.

Remote validation passed on both the Spark and 3090 hosts:

```bash
.venv/bin/python -m pytest tests/v1/kv_connector/unit/test_route_trace.py -v
.venv/bin/python -m pytest \
  tests/kernels/moe/test_expert_lru_cache.py::test_prewarm_uses_cache_path_and_filters_invalid_ids -v
```

Results on each host:

- `tests/v1/kv_connector/unit/test_route_trace.py`: 4 passed.
- `test_prewarm_uses_cache_path_and_filters_invalid_ids`: 1 passed.

## Live Smoke Test

A two-node live smoke test completed successfully with:

- Spark as LMCache KV producer and route-trace producer.
- RTX 3090 as LMCache KV consumer and route-trace consumer.
- Transfer id: `live-route-1779834907`.
- Prompt prefill request on Spark: HTTP 200, about 18.57 seconds.
- Decode request on the 3090: HTTP 200, about 0.59 seconds, 24 completion
  tokens.

Relevant log evidence:

- Spark route channel connected:
  `Route trace sender connected to tcp://192.168.1.48:5557`.
- 3090 route channel listening:
  `Route trace receiver listening on tcp://0.0.0.0:5557`.
- Spark returned `prompt_routed_experts`, proving the producer had real
  routing decisions from prefill.
- Spark stored KV:
  `Stored 15 out of total 15 tokens`.
- 3090 completed NIXL initialization and memory registration.
- 3090 had an LMCache hit:
  `LMCache hit tokens: 15, need to load: 14`.
- 3090 retrieved KV:
  `Retrieved 15 out of 15 required tokens`.

This is enough for a functional smoke test: the fork can run the intended
two-node prefill/decode path, transfer KV, expose real prefill routing, and run
decode successfully with expert caching enabled.

It is not enough for a performance claim. The current logs prove route-channel
startup and request-level routed expert capture, but they do not yet emit an
INFO-level per-request confirmation that a route summary was popped and used to
prewarm a specific number of expert slots.

## Operational Findings

The route trace currently depends on an explicit transfer id. The same id must
be present in both the prefill request and decode request through
`kv_transfer_params.transfer_id` or
`kv_transfer_params.route_trace_transfer_id`.

Both nodes used a fixed `PYTHONHASHSEED=123` so LMCache request keys stayed
stable across producer and consumer.

The 3090 needed `VLLM_USE_FLASHINFER_SAMPLER=0` because the host did not have a
complete local CUDA compiler setup for FlashInfer sampler compilation.

The Spark prefill server needed `--no-async-scheduling` with
`--enable-return-routed-experts`, matching current vLLM constraints.

The Spark run used `--moe-backend triton` to avoid long FlashInfer/CUTLASS JIT
startup in this environment.

The 3090 OLMoE live run needed `--moe-expert-cache-size 64`. Smaller cache
sizes failed for this prompt because the decode path saw more unique active
experts than the configured cache capacity. `8` was too small for the live
prompt; `64` succeeded.

The 3090 firewall initially rejected Spark TCP connections. For live tests,
the decode host must allow Spark traffic to the API port, route-trace port, and
LMCache/NIXL/UCX ports.

The current LMCache example config in this repo needed runtime adjustment for
modern LMCache PD configuration. The older `enable_nixl` style was not
sufficient in the tested environment.

## Gaps Before Production

Add route-trace observability. The next change should emit request-scoped
INFO-level counters for chunks received, complete summaries stored, summaries
popped, layers touched, experts selected, and prewarm hits/misses.

Integrate transfer-id propagation in the proxy or orchestration layer. Manual
matching is acceptable for smoke tests, but production use needs one request
path that writes compatible KV and route-trace metadata to both nodes.

Harden backpressure behavior. The current sender is deliberately best effort
and disables route prefetch on queue pressure or send failure. Production
testing should measure whether this policy is acceptable or whether bounded
replay, per-request dropping, or explicit telemetry is needed.

Measure route-channel latency against KV arrival and first decode-layer use.
The design only helps if route summaries arrive early enough to overlap expert
H2D copies with KV transfer and scheduling slack.

Benchmark prewarm value independently from KV transfer. Useful metrics include
expert cache miss count, H2D copy time, first-token latency, inter-token
latency, and wall-clock decode time with and without route trace.

Support smaller expert caches. The current cache provider raises when a single
decode step needs more unique experts than capacity. That is correct for the
existing implementation, but a production path may need scheduling constraints,
prompt/model-specific sizing guidance, or a provider mode that tolerates
partial caching.

Update the LMCache disaggregated examples to the current LMCache PD schema and
document the required ports. The route trace integration is easier to operate
once the baseline two-node KV transfer config is reproducible without manual
patching.

## Conclusion

The architecture is technically viable as a prototype. It uses real routing
decisions from prefill instead of predicting experts ahead of hidden states,
keeps route data off the KV transport path, and lets the decode node treat the
trace as a non-critical prefetch hint.

The remaining work is mostly engineering rigor: observability, orchestration,
benchmarking, and operational hardening. The live Spark/3090 smoke test is a
valid proof that the pieces can run together, but not yet proof that the route
side channel improves latency under realistic load.
