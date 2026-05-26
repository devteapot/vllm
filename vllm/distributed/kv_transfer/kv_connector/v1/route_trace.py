# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Best-effort MoE route-trace side channel for P/D experiments.

The route trace is an optimization hint only. KV transfer remains the source of
truth for correctness; missing, late, or malformed route chunks should only
reduce expert-cache prewarming quality.
"""

from __future__ import annotations

import queue
import threading
from collections import Counter, OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import zmq
from msgspec import msgpack

from vllm.logger import init_logger
from vllm.utils.network_utils import (
    is_valid_ipv6_address,
    make_zmq_path,
    make_zmq_socket,
    split_zmq_path,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

ROUTE_TRACE_EXTRA_CONFIG_KEY = "route_trace"
ROUTE_TRACE_VERSION = 1


RouteTraceRole = Literal["producer", "consumer"]


@dataclass(frozen=True)
class RouteTraceConfig:
    enabled: bool = False
    role: RouteTraceRole | None = None
    host: str = "127.0.0.1"
    port: int = 5557
    max_queue_chunks: int = 1024
    max_chunk_tokens: int = 256
    max_summaries: int = 1024
    drop_policy: Literal["disable_prefetch"] = "disable_prefetch"

    @property
    def path(self) -> str:
        return make_zmq_path("tcp", self.host, self.port)


def get_route_trace_config(vllm_config: VllmConfig) -> RouteTraceConfig:
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None:
        return RouteTraceConfig()

    raw = kv_transfer_config.kv_connector_extra_config.get(ROUTE_TRACE_EXTRA_CONFIG_KEY)
    if not isinstance(raw, dict) or not raw.get("enabled", False):
        return RouteTraceConfig()

    role = raw.get("role")
    if role is None:
        if kv_transfer_config.is_kv_producer and not kv_transfer_config.is_kv_consumer:
            role = "producer"
        elif (
            kv_transfer_config.is_kv_consumer and not kv_transfer_config.is_kv_producer
        ):
            role = "consumer"

    if role not in ("producer", "consumer"):
        logger.warning(
            "Route trace is enabled but role=%r is invalid or ambiguous; disabling.",
            role,
        )
        return RouteTraceConfig()

    return RouteTraceConfig(
        enabled=True,
        role=cast(RouteTraceRole, role),
        host=str(raw.get("host", "127.0.0.1")),
        port=int(raw.get("port", 5557)),
        max_queue_chunks=int(raw.get("max_queue_chunks", 1024)),
        max_chunk_tokens=int(raw.get("max_chunk_tokens", 256)),
        max_summaries=int(raw.get("max_summaries", 1024)),
        drop_policy="disable_prefetch",
    )


def _compact_route_array(route_data: np.ndarray) -> np.ndarray:
    min_id = int(route_data.min(initial=0))
    max_id = int(route_data.max(initial=0))
    if min_id >= 0 and max_id <= np.iinfo(np.uint8).max:
        dtype = np.uint8
    elif min_id >= 0 and max_id <= np.iinfo(np.uint16).max:
        dtype = np.uint16
    else:
        dtype = np.int32
    return np.ascontiguousarray(route_data.astype(dtype, copy=False))


def iter_route_trace_payloads(
    *,
    transfer_id: str,
    request_id: str,
    routed_experts: np.ndarray,
    prompt_len: int,
    max_chunk_tokens: int,
) -> Iterable[dict[str, Any]]:
    """Yield compact route-trace payloads for the prompt portion of a request."""
    if routed_experts.ndim != 3:
        raise ValueError(
            "routed_experts must have shape (tokens, layers, top_k); "
            f"got {routed_experts.shape}."
        )

    num_prompt_tokens = min(prompt_len, routed_experts.shape[0])
    if num_prompt_tokens <= 0:
        return

    max_chunk_tokens = max(1, max_chunk_tokens)
    prompt_routes = routed_experts[:num_prompt_tokens]
    num_layers = int(prompt_routes.shape[1])
    top_k = int(prompt_routes.shape[2])

    for token_start in range(0, num_prompt_tokens, max_chunk_tokens):
        token_end = min(token_start + max_chunk_tokens, num_prompt_tokens)
        data = _compact_route_array(prompt_routes[token_start:token_end])
        yield {
            "type": "route_trace",
            "version": ROUTE_TRACE_VERSION,
            "transfer_id": transfer_id,
            "request_id": request_id,
            "token_start": token_start,
            "token_count": token_end - token_start,
            "prompt_token_count": num_prompt_tokens,
            "num_layers": num_layers,
            "top_k": top_k,
            "dtype": data.dtype.name,
            "shape": data.shape,
            "is_last": token_end == num_prompt_tokens,
            "data": data.tobytes(),
        }


class RouteTraceSender:
    """Async best-effort PUSH sender for route-trace payloads."""

    def __init__(self, config: RouteTraceConfig):
        self.config = config
        self._ctx = zmq.Context()
        self._socket = self._ctx.socket(zmq.PUSH)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.SNDHWM, config.max_queue_chunks)
        self._socket.setsockopt(zmq.SNDTIMEO, 100)
        self._socket.setsockopt(zmq.IMMEDIATE, 1)
        scheme, host, _ = split_zmq_path(config.path)
        if scheme == "tcp" and is_valid_ipv6_address(host):
            self._socket.setsockopt(zmq.IPV6, 1)
        self._socket.connect(config.path)
        self._encoder = msgpack.Encoder()
        self._queue: queue.Queue[bytes] = queue.Queue(maxsize=config.max_queue_chunks)
        self._stop = threading.Event()
        self._disabled = False
        self._thread = threading.Thread(
            target=self._run, name="route-trace-sender", daemon=True
        )
        self._thread.start()
        logger.info("Route trace sender connected to %s", config.path)

    @property
    def disabled(self) -> bool:
        return self._disabled

    def enqueue(
        self,
        *,
        transfer_id: str,
        request_id: str,
        routed_experts: np.ndarray,
        prompt_len: int,
    ) -> bool:
        if self._disabled:
            return False

        try:
            payloads = iter_route_trace_payloads(
                transfer_id=transfer_id,
                request_id=request_id,
                routed_experts=routed_experts,
                prompt_len=prompt_len,
                max_chunk_tokens=self.config.max_chunk_tokens,
            )
            for payload in payloads:
                self._queue.put_nowait(self._encoder.encode(payload))
        except queue.Full:
            self._disable("route trace queue is full")
            return False
        except Exception:
            logger.exception("Failed to enqueue route trace for %s", request_id)
            self._disable("route trace enqueue failed")
            return False
        return True

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._socket.close(linger=0)
        self._ctx.term()

    def _run(self) -> None:
        while not self._stop.is_set() or not self._queue.empty():
            try:
                bufs = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                self._socket.send(bufs)
            except zmq.Again:
                self._disable("route trace receiver is not ready")
            except Exception:
                logger.exception("Failed to send route trace chunk")
                self._disable("route trace send failed")

    def _disable(self, reason: str) -> None:
        if not self._disabled:
            logger.warning("Disabling route trace prefetch hints: %s.", reason)
        self._disabled = True
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break


@dataclass
class RouteTraceSummary:
    transfer_id: str
    request_id: str | None = None
    token_count: int = 0
    prompt_token_count: int | None = None
    num_layers: int | None = None
    top_k: int | None = None
    complete: bool = False
    _counts: dict[int, Counter[int]] = field(default_factory=dict)

    def add_payload(self, payload: dict[str, Any]) -> None:
        raw_data = payload["data"]
        if isinstance(raw_data, bytes | bytearray | memoryview):
            dtype = np.dtype(str(payload["dtype"]))
            shape = tuple(int(dim) for dim in payload["shape"])
            data = np.frombuffer(raw_data, dtype=dtype).reshape(shape)
        else:
            data = np.asarray(raw_data)
        if data.ndim != 3:
            raise ValueError(f"route trace data must be 3D; got {data.shape}")

        if self.request_id is None:
            self.request_id = str(payload.get("request_id", ""))
        self.prompt_token_count = int(payload.get("prompt_token_count", data.shape[0]))
        self.num_layers = int(payload.get("num_layers", data.shape[1]))
        self.top_k = int(payload.get("top_k", data.shape[2]))
        self.token_count += int(payload.get("token_count", data.shape[0]))
        self.complete = self.complete or bool(payload.get("is_last", False))

        for layer_id in range(data.shape[1]):
            counts = self._counts.setdefault(layer_id, Counter())
            values, value_counts = np.unique(data[:, layer_id, :], return_counts=True)
            for expert_id, count in zip(values.tolist(), value_counts.tolist()):
                expert_id = int(expert_id)
                if expert_id >= 0:
                    counts[expert_id] += int(count)

    def top_experts(self, layer_id: int, limit: int) -> list[int]:
        counts = self._counts.get(layer_id)
        if not counts or limit <= 0:
            return []
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        return [expert_id for expert_id, _ in ranked[:limit]]


class RouteTraceReceiver:
    """Background PULL receiver that reduces route chunks into summaries."""

    def __init__(self, config: RouteTraceConfig):
        self.config = config
        self._ctx = zmq.Context()
        self._socket = make_zmq_socket(
            self._ctx, config.path, zmq.PULL, bind=True, linger=0
        )
        self._socket.setsockopt(zmq.RCVHWM, config.max_queue_chunks)
        self._decoder = msgpack.Decoder()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._summaries: OrderedDict[str, RouteTraceSummary] = OrderedDict()
        self._thread = threading.Thread(
            target=self._run, name="route-trace-receiver", daemon=True
        )
        self._thread.start()
        logger.info("Route trace receiver listening on %s", config.path)

    def pop_summary(
        self, transfer_id: str, *, require_complete: bool = False
    ) -> RouteTraceSummary | None:
        with self._lock:
            summary = self._summaries.get(transfer_id)
            if summary is None:
                return None
            if require_complete and not summary.complete:
                return None
            return self._summaries.pop(transfer_id, None)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._socket.close(linger=0)
        self._ctx.term()

    def _run(self) -> None:
        poller = zmq.Poller()
        poller.register(self._socket, zmq.POLLIN)
        while not self._stop.is_set():
            try:
                events = dict(poller.poll(100))
                if self._socket not in events:
                    continue
                payload = self._decoder.decode(self._socket.recv())
                self._handle_payload(payload)
            except zmq.ContextTerminated:
                return
            except Exception:
                logger.exception("Failed to receive route trace chunk")

    def _handle_payload(self, payload: dict[str, Any]) -> None:
        if payload.get("type") != "route_trace":
            return
        if int(payload.get("version", -1)) != ROUTE_TRACE_VERSION:
            logger.warning("Ignoring unsupported route trace payload: %s", payload)
            return

        transfer_id = str(payload["transfer_id"])
        with self._lock:
            summary = self._summaries.get(transfer_id)
            if summary is None:
                summary = RouteTraceSummary(transfer_id=transfer_id)
                self._summaries[transfer_id] = summary
                self._evict_if_needed()
            else:
                self._summaries.move_to_end(transfer_id)
            summary.add_payload(payload)

    def _evict_if_needed(self) -> None:
        while len(self._summaries) > self.config.max_summaries:
            self._summaries.popitem(last=False)


def maybe_create_route_trace_sender(
    vllm_config: VllmConfig,
) -> RouteTraceSender | None:
    config = get_route_trace_config(vllm_config)
    if not config.enabled or config.role != "producer":
        return None
    return RouteTraceSender(config)


def maybe_create_route_trace_receiver(
    vllm_config: VllmConfig,
) -> RouteTraceReceiver | None:
    config = get_route_trace_config(vllm_config)
    if not config.enabled or config.role != "consumer":
        return None
    return RouteTraceReceiver(config)
