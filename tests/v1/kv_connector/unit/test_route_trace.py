# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import socket
import threading
import time
from collections import OrderedDict

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.v1.route_trace import (
    RouteTraceConfig,
    RouteTraceReceiver,
    RouteTraceSender,
    RouteTraceSummary,
    iter_route_trace_payloads,
)


def _payload_data(payload: dict) -> np.ndarray:
    return np.frombuffer(payload["data"], dtype=payload["dtype"]).reshape(
        payload["shape"]
    )


def test_iter_route_trace_payloads_chunks_prompt_only_and_compacts():
    routes = np.arange(5 * 2 * 2, dtype=np.int64).reshape(5, 2, 2)

    payloads = list(
        iter_route_trace_payloads(
            transfer_id="xfer-1",
            request_id="req-1",
            routed_experts=routes,
            prompt_len=3,
            max_chunk_tokens=2,
        )
    )

    assert len(payloads) == 2
    assert [payload["token_count"] for payload in payloads] == [2, 1]
    assert [payload["token_start"] for payload in payloads] == [0, 2]
    assert [payload["is_last"] for payload in payloads] == [False, True]
    assert payloads[0]["dtype"] == "uint8"
    assert _payload_data(payloads[0]).dtype == np.uint8
    np.testing.assert_array_equal(_payload_data(payloads[0]), routes[:2])
    np.testing.assert_array_equal(_payload_data(payloads[1]), routes[2:3])


def test_route_trace_summary_ranks_experts_by_layer():
    routes = np.array(
        [
            [[1, 2], [3, 3]],
            [[1, 2], [4, 3]],
            [[2, 2], [4, 5]],
        ],
        dtype=np.int64,
    )
    payload = next(
        iter_route_trace_payloads(
            transfer_id="xfer-1",
            request_id="req-1",
            routed_experts=routes,
            prompt_len=3,
            max_chunk_tokens=8,
        )
    )

    summary = RouteTraceSummary(transfer_id="xfer-1")
    summary.add_payload(payload)

    assert summary.complete
    assert summary.token_count == 3
    assert summary.top_experts(layer_id=0, limit=2) == [2, 1]
    assert summary.top_experts(layer_id=1, limit=3) == [3, 4, 5]


def test_route_trace_receiver_keeps_incomplete_summary_until_complete():
    receiver = object.__new__(RouteTraceReceiver)
    receiver._lock = threading.Lock()
    receiver._summaries = OrderedDict(
        [("xfer-1", RouteTraceSummary(transfer_id="xfer-1"))]
    )

    assert receiver.pop_summary("xfer-1", require_complete=True) is None
    assert "xfer-1" in receiver._summaries

    receiver._summaries["xfer-1"].complete = True
    summary = receiver.pop_summary("xfer-1", require_complete=True)
    assert summary is not None
    assert summary.transfer_id == "xfer-1"
    assert "xfer-1" not in receiver._summaries


def test_route_trace_sender_receiver_smoke():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    config = RouteTraceConfig(
        enabled=True,
        role="consumer",
        port=port,
        max_chunk_tokens=2,
    )
    receiver = RouteTraceReceiver(config)
    sender = RouteTraceSender(config)
    try:
        assert sender.enqueue(
            transfer_id="xfer-zmq",
            request_id="req-1",
            routed_experts=np.array([[[1, 2]], [[2, 2]], [[3, 2]]], dtype=np.int64),
            prompt_len=3,
        )

        deadline = time.time() + 3.0
        summary = None
        while time.time() < deadline:
            summary = receiver.pop_summary("xfer-zmq", require_complete=True)
            if summary is not None:
                break
            time.sleep(0.05)

        assert summary is not None
        assert summary.top_experts(layer_id=0, limit=3) == [2, 1, 3]
    finally:
        sender.close()
        receiver.close()
