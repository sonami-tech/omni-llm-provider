#!/usr/bin/env python3
"""Hermetic unit tests for live HTTP suite oracles, SSE parse, and retry policy.

No network. Run:
  python3 -m unittest tools.live_http_suite.tests.test_hermetic -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.live_http_suite.client import should_retry_transport  # noqa: E402
from tools.live_http_suite.config import (  # noqa: E402
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_DUAL_MODE_MODEL,
    SuiteConfig,
)
from tools.live_http_suite import oracles as O  # noqa: E402


class ConfigTests(unittest.TestCase):
    def test_dual_mode_off_from_env_before_pin(self) -> None:
        # WHY: skip flag must be readable before dual-mode pin is resolved so a
        # missing Grok catalog entry never becomes an inferred post-4xx skip.
        import os
        from unittest import mock

        with mock.patch.dict(os.environ, {"OMNI_TEST_DUAL_MODE_OFF": "1"}, clear=False):
            cfg = SuiteConfig.from_env()
            self.assertTrue(cfg.dual_mode_off)
            # Pin is still populated (for when flag is cleared later); skip is separate.
            self.assertEqual(cfg.dual_mode_model, DEFAULT_DUAL_MODE_MODEL)

    def test_cli_dual_mode_off_overrides_env_false(self) -> None:
        import os
        from unittest import mock

        with mock.patch.dict(os.environ, {"OMNI_TEST_DUAL_MODE_OFF": "0"}, clear=False):
            cfg = SuiteConfig.from_env(dual_mode_off=True)
            self.assertTrue(cfg.dual_mode_off)

    def test_responses_model_defaults_to_claude_pin(self) -> None:
        import os
        from unittest import mock

        with mock.patch.dict(
            os.environ,
            {
                "OMNI_TEST_CLAUDE_MODEL": "claude-haiku-4-5-20251001",
            },
            clear=False,
        ):
            # Clear responses override if present
            env = dict(os.environ)
            env.pop("OMNI_TEST_RESPONSES_MODEL", None)
            with mock.patch.dict(os.environ, env, clear=True):
                cfg = SuiteConfig.from_env()
                self.assertEqual(cfg.responses_model, "claude-haiku-4-5-20251001")


class RetryPolicyTests(unittest.TestCase):
    def test_retry_on_connection_before_body(self) -> None:
        self.assertTrue(
            should_retry_transport(
                status=None, connection_error=True, body_bytes_received=False
            )
        )

    def test_no_retry_after_body_bytes(self) -> None:
        # WHY: once stream/body bytes start, retry would hide partial delivery
        # and can duplicate side effects. Semantic failures also must not retry.
        self.assertFalse(
            should_retry_transport(
                status=503, connection_error=False, body_bytes_received=True
            )
        )
        self.assertFalse(
            should_retry_transport(
                status=None, connection_error=True, body_bytes_received=True
            )
        )

    def test_retry_429_and_5xx_before_body(self) -> None:
        self.assertTrue(
            should_retry_transport(
                status=429, connection_error=False, body_bytes_received=False
            )
        )
        self.assertTrue(
            should_retry_transport(
                status=502, connection_error=False, body_bytes_received=False
            )
        )

    def test_no_retry_on_4xx_client_errors(self) -> None:
        self.assertFalse(
            should_retry_transport(
                status=400, connection_error=False, body_bytes_received=False
            )
        )
        self.assertFalse(
            should_retry_transport(
                status=404, connection_error=False, body_bytes_received=False
            )
        )


class SseParseTests(unittest.TestCase):
    def test_parse_named_events_and_done(self) -> None:
        raw = (
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","delta":"hi"}\n'
            "\n"
            "event: response.completed\n"
            'data: {"type":"response.completed"}\n'
            "\n"
            "data: [DONE]\n"
            "\n"
        )
        events = O.parse_sse(raw)
        self.assertEqual(len(events), 3)
        self.assertEqual(events[0].event, "response.output_text.delta")
        self.assertIn("hi", events[0].data)
        self.assertEqual(events[2].data, "[DONE]")

    def test_multiline_data_joined(self) -> None:
        raw = "data: {\"a\":1}\ndata: line2\n\n"
        events = O.parse_sse(raw)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].data, '{"a":1}\nline2')


class OpenAiErrorOracleTests(unittest.TestCase):
    def test_unknown_model_nonstream_pass(self) -> None:
        body = json.dumps(
            {"error": {"message": "unknown model", "type": "invalid_request_error", "code": None}}
        )
        r = O.oracle_unknown_model_nonstream(
            400, {"Content-Type": "application/json"}, body
        )
        self.assertTrue(r.ok, r.reason)

    def test_unknown_model_rejects_auth_as_false_green(self) -> None:
        # WHY: 401/403/429 must not be counted as unknown-model success.
        body = json.dumps({"error": {"message": "nope", "type": "authentication_error"}})
        for status in (401, 403, 429):
            r = O.oracle_unknown_model_nonstream(
                status, {"Content-Type": "application/json"}, body
            )
            self.assertFalse(r.ok, f"status {status} must fail")
            self.assertIn("false green", r.reason)

    def test_unknown_model_rejects_5xx(self) -> None:
        r = O.oracle_unknown_model_nonstream(
            500, {"Content-Type": "application/json"}, '{"error":{"message":"x"}}'
        )
        self.assertFalse(r.ok)


class StreamXErrorOracleTests(unittest.TestCase):
    def test_path_a_json_error(self) -> None:
        body = json.dumps(
            {
                "error": {
                    "message": "unknown model 'no-such-model-xyz'",
                    "type": "invalid_request_error",
                }
            }
        )
        r = O.oracle_stream_x_error(404, {"Content-Type": "application/json"}, body)
        self.assertTrue(r.ok, r.reason)

    def test_path_b_error_frame(self) -> None:
        raw = (
            'data: {"error":{"message":"bad model","type":"invalid_request_error"}}\n'
            "\n"
            "data: [DONE]\n"
            "\n"
        )
        r = O.oracle_stream_x_error(200, {"Content-Type": "text/event-stream"}, raw)
        self.assertTrue(r.ok, r.reason)

    def test_empty_stream_fails(self) -> None:
        r = O.oracle_stream_x_error(200, {"Content-Type": "text/event-stream"}, "")
        self.assertFalse(r.ok)
        self.assertIn("empty", r.reason.lower())

    def test_normal_success_stream_fails(self) -> None:
        # A happy chat stream with stop + content must not pass as stream×error.
        raw = (
            'data: {"choices":[{"delta":{"content":"hello"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        r = O.oracle_stream_x_error(200, {"Content-Type": "text/event-stream"}, raw)
        self.assertFalse(r.ok, r.reason)

    def test_mixed_error_and_success_fails(self) -> None:
        # WHY: error key must not suppress rejection of normal stop+content.
        raw = (
            'data: {"error":null,"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        r = O.oracle_stream_x_error(200, {"Content-Type": "text/event-stream"}, raw)
        self.assertFalse(r.ok, r.reason)

    def test_error_null_alone_not_error_signal(self) -> None:
        raw = (
            'data: {"error":null,"choices":[{"delta":{},"finish_reason":null}]}\n\n'
            "data: [DONE]\n\n"
        )
        r = O.oracle_stream_x_error(200, {"Content-Type": "text/event-stream"}, raw)
        self.assertFalse(r.ok, r.reason)

    def test_auth_status_fails(self) -> None:
        r = O.oracle_stream_x_error(
            401, {"Content-Type": "application/json"}, '{"error":{"message":"x"}}'
        )
        self.assertFalse(r.ok)


class DroppedToolChoiceOracleTests(unittest.TestCase):
    def test_token_in_merged_value_passes(self) -> None:
        r = O.oracle_dropped_tool_choice({"X-Omni-Dropped": "max_tokens, tool_choice"})
        self.assertTrue(r.ok, r.reason)

    def test_missing_header_fails(self) -> None:
        r = O.oracle_dropped_tool_choice({"Content-Type": "application/json"})
        self.assertFalse(r.ok)

    def test_other_token_only_fails(self) -> None:
        r = O.oracle_dropped_tool_choice({"x-omni-dropped": "max_tokens"})
        self.assertFalse(r.ok)
        self.assertIn("tool_choice", r.reason)


class StreamForcedToolOracleTests(unittest.TestCase):
    def test_assembles_name_args_and_terminal(self) -> None:
        raw = (
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function",'
            '"function":{"name":"get_weather","arguments":"{\\"city\\""}}]},'
            '"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
            '"function":{"arguments":":\\"Paris\\"}"}}]},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
            "data: [DONE]\n\n"
        )
        r = O.oracle_stream_forced_tool(
            200,
            {"Content-Type": "text/event-stream"},
            raw,
            expected_name="get_weather",
        )
        self.assertTrue(r.ok, r.reason)

    def test_bad_args_json_fails(self) -> None:
        raw = (
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function",'
            '"function":{"name":"get_weather","arguments":"{not-json"}}]},'
            '"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
            "data: [DONE]\n\n"
        )
        r = O.oracle_stream_forced_tool(
            200,
            {"Content-Type": "text/event-stream"},
            raw,
            expected_name="get_weather",
        )
        self.assertFalse(r.ok)
        self.assertIn("JSON", r.reason)

    def test_array_args_fails(self) -> None:
        raw = (
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function",'
            '"function":{"name":"get_weather","arguments":"[1,2]"}}]},'
            '"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
            "data: [DONE]\n\n"
        )
        r = O.oracle_stream_forced_tool(
            200,
            {"Content-Type": "text/event-stream"},
            raw,
            expected_name="get_weather",
        )
        self.assertFalse(r.ok)
        self.assertIn("object", r.reason)

    def test_error_frame_fails(self) -> None:
        raw = (
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function",'
            '"function":{"name":"get_weather","arguments":"{\\"city\\":\\"x\\"}"}}]},'
            '"finish_reason":null}]}\n\n'
            'data: {"error":{"message":"boom"}}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
            "data: [DONE]\n\n"
        )
        r = O.oracle_stream_forced_tool(
            200,
            {"Content-Type": "text/event-stream"},
            raw,
            expected_name="get_weather",
        )
        self.assertFalse(r.ok)
        self.assertIn("error", r.reason.lower())


class ResponsesStreamOracleTests(unittest.TestCase):
    def test_happy_text_and_terminal(self) -> None:
        raw = (
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","delta":"pong"}\n\n'
            "event: response.completed\n"
            'data: {"type":"response.completed"}\n\n'
        )
        r = O.oracle_responses_stream_happy(
            200, {"Content-Type": "text/event-stream"}, raw
        )
        self.assertTrue(r.ok, r.reason)

    def test_metadata_only_empty_text_fails(self) -> None:
        # WHY: lifecycle frames alone are a false green for "happy stream".
        raw = (
            "event: response.created\n"
            'data: {"type":"response.created"}\n\n'
            "event: response.completed\n"
            'data: {"type":"response.completed"}\n\n'
        )
        r = O.oracle_responses_stream_happy(
            200, {"Content-Type": "text/event-stream"}, raw
        )
        self.assertFalse(r.ok)

    def test_envelope_only_text_without_deltas_fails(self) -> None:
        # WHY: collapsed non-stream-as-stream must not green the happy path.
        raw = (
            "event: response.completed\n"
            'data: {"type":"response.completed","response":{"status":"completed",'
            '"output_text":"pong"}}\n\n'
        )
        r = O.oracle_responses_stream_happy(
            200, {"Content-Type": "text/event-stream"}, raw
        )
        self.assertFalse(r.ok)
        self.assertIn("delta", r.reason.lower())

    def test_partial_text_then_failed_fails(self) -> None:
        # WHY: partial text + response.failed must not green the happy path.
        raw = (
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","delta":"hi"}\n\n'
            "event: response.failed\n"
            'data: {"type":"response.failed","error":{"message":"boom"}}\n\n'
        )
        r = O.oracle_responses_stream_happy(
            200, {"Content-Type": "text/event-stream"}, raw
        )
        self.assertFalse(r.ok)
        self.assertIn("failed", r.reason.lower())


class CountTokensOracleTests(unittest.TestCase):
    def test_monotonic(self) -> None:
        r = O.oracle_count_tokens_pair(200, {"input_tokens": 3}, 200, {"input_tokens": 40})
        self.assertTrue(r.ok, r.reason)

    def test_equal_fails(self) -> None:
        r = O.oracle_count_tokens_pair(200, {"input_tokens": 10}, 200, {"input_tokens": 10})
        self.assertFalse(r.ok)

    def test_zero_fails(self) -> None:
        r = O.oracle_count_tokens_pair(200, {"input_tokens": 0}, 200, {"input_tokens": 5})
        self.assertFalse(r.ok)


class DualModeOracleTests(unittest.TestCase):
    def test_anthropic_message_shape(self) -> None:
        body = {
            "type": "message",
            "role": "assistant",
            "model": "grok-4.5",
            "content": [{"type": "text", "text": "pong"}],
        }
        r = O.oracle_anthropic_message(200, body, expected_model_substr="grok-4.5")
        self.assertTrue(r.ok, r.reason)

    def test_empty_content_fails(self) -> None:
        r = O.oracle_anthropic_message(
            200, {"type": "message", "role": "assistant", "content": []}
        )
        self.assertFalse(r.ok)

    def test_missing_type_fails(self) -> None:
        r = O.oracle_anthropic_message(
            200, {"role": "assistant", "content": [{"type": "text", "text": "x"}]}
        )
        self.assertFalse(r.ok)

    def test_empty_text_block_fails(self) -> None:
        r = O.oracle_anthropic_message(
            200,
            {"type": "message", "role": "assistant", "content": [{"type": "text", "text": ""}]},
        )
        self.assertFalse(r.ok)

    def test_claude_model_misroute_fails(self) -> None:
        body = {
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5-20251001",
            "content": [{"type": "text", "text": "pong"}],
        }
        r = O.oracle_anthropic_message(200, body, expected_model_substr="grok-4.5")
        self.assertFalse(r.ok)

    def test_non_200_fails(self) -> None:
        r = O.oracle_anthropic_message(400, {"type": "error", "error": {"message": "x"}})
        self.assertFalse(r.ok)


class ModelPinTests(unittest.TestCase):
    def test_require_pin_present(self) -> None:
        r = O.require_pin_in_models(
            DEFAULT_CLAUDE_MODEL, {DEFAULT_CLAUDE_MODEL, "grok-4.5"}
        )
        self.assertTrue(r.ok)

    def test_require_pin_missing_fails_loud(self) -> None:
        r = O.require_pin_in_models("claude-haiku-4-5-20251001", {"grok-4.5"})
        self.assertFalse(r.ok)
        self.assertIn("missing", r.reason)

    def test_tool_loop_nonce_and_final(self) -> None:
        self.assertTrue(O.is_digit_nonce("123456"))
        self.assertFalse(O.is_digit_nonce("12345"))  # need >= 6
        self.assertFalse(O.is_digit_nonce("12ab56"))
        body = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "The code is 84729103 done."},
                    "finish_reason": "stop",
                }
            ]
        }
        r = O.oracle_final_text_contains_nonce(body, "84729103")
        self.assertTrue(r.ok, r.reason)
        r2 = O.oracle_final_text_contains_nonce(body, "000000")
        self.assertFalse(r2.ok)


class ChatToolCallOracleTests(unittest.TestCase):
    def test_turn1_requires_tool_calls(self) -> None:
        body = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "report_nonce", "arguments": "{}"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
        r = O.oracle_chat_tool_calls_nonstream(body, expected_name="report_nonce")
        self.assertTrue(r.ok, r.reason)

    def test_missing_tool_calls_fails(self) -> None:
        body = {
            "choices": [
                {"message": {"role": "assistant", "content": "no tools"}, "finish_reason": "stop"}
            ]
        }
        r = O.oracle_chat_tool_calls_nonstream(body)
        self.assertFalse(r.ok)


class ClientRetryLoopTests(unittest.TestCase):
    """Hermetic coverage of LiveHttpClient.request retry loop (no real network)."""

    def test_retries_503_without_reading_body_then_returns_200(self) -> None:
        from tools.live_http_suite.client import LiveHttpClient

        client = LiveHttpClient("http://127.0.0.1:9", max_transport_retries=3, retry_backoff_s=0)
        calls: list[int] = []
        bodies_read: list[bool] = []

        class FakeReader:
            def __init__(self, body: str) -> None:
                self._body = body
                self.closed = False
                self.bytes_received = 0

            def read_body(self, *, deadline: float) -> str:  # noqa: ARG002
                bodies_read.append(True)
                return self._body

            def close(self) -> None:
                self.closed = True

        def fake_once(method, path, *, data, headers, deadline):  # noqa: ANN001, ARG001
            calls.append(1)
            if len(calls) < 3:
                return 503, {"Content-Type": "application/json"}, FakeReader("retry-me")
            return 200, {"Content-Type": "application/json"}, FakeReader('{"ok":true}')

        client._once_headers = fake_once  # type: ignore[method-assign]
        resp = client.request("GET", "/health")
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.body, '{"ok":true}')
        self.assertEqual(len(calls), 3)
        # First two attempts must abandon body unread (only final read_body).
        self.assertEqual(bodies_read, [True])

    def test_retry_false_does_not_retry_503(self) -> None:
        from tools.live_http_suite.client import LiveHttpClient

        client = LiveHttpClient("http://127.0.0.1:9", max_transport_retries=5, retry_backoff_s=0)
        calls: list[int] = []

        class FakeReader:
            bytes_received = 0

            def read_body(self, *, deadline: float) -> str:  # noqa: ARG002
                return "err"

            def close(self) -> None:
                return None

        def fake_once(method, path, *, data, headers, deadline):  # noqa: ANN001, ARG001
            calls.append(1)
            return 503, {}, FakeReader()

        client._once_headers = fake_once  # type: ignore[method-assign]
        resp = client.request("GET", "/x", retry=False)
        self.assertEqual(resp.status, 503)
        self.assertEqual(len(calls), 1)

    def test_final_503_still_returns_body(self) -> None:
        from tools.live_http_suite.client import LiveHttpClient

        client = LiveHttpClient("http://127.0.0.1:9", max_transport_retries=2, retry_backoff_s=0)

        class FakeReader:
            def __init__(self, body: str) -> None:
                self._body = body
                self.bytes_received = 0

            def read_body(self, *, deadline: float) -> str:  # noqa: ARG002
                return self._body

            def close(self) -> None:
                return None

        n = {"i": 0}

        def fake_once(method, path, *, data, headers, deadline):  # noqa: ANN001, ARG001
            n["i"] += 1
            return 503, {}, FakeReader(f"body-{n['i']}")

        client._once_headers = fake_once  # type: ignore[method-assign]
        resp = client.request("GET", "/x")
        self.assertEqual(resp.status, 503)
        self.assertEqual(resp.body, "body-2")

    def test_no_retry_after_partial_body_bytes(self) -> None:
        # WHY: mid-body failure must not re-issue the request (harness rule).
        from tools.live_http_suite.client import LiveHttpClient, TransportError

        client = LiveHttpClient("http://127.0.0.1:9", max_transport_retries=5, retry_backoff_s=0)
        calls: list[int] = []

        class FakeReader:
            bytes_received = 0

            def read_body(self, *, deadline: float) -> str:  # noqa: ARG002
                self.bytes_received = 12
                raise TransportError("incomplete after 12 bytes")

            def close(self) -> None:
                return None

        def fake_once(method, path, *, data, headers, deadline):  # noqa: ANN001, ARG001
            calls.append(1)
            return 200, {}, FakeReader()

        client._once_headers = fake_once  # type: ignore[method-assign]
        with self.assertRaises(TransportError):
            client.request("GET", "/x")
        self.assertEqual(len(calls), 1, "must not retry after body bytes received")


class SummarizeTests(unittest.TestCase):
    def test_empty_outcomes_exit_nonzero(self) -> None:
        from tools.live_http_suite.suite import TestOutcome, summarize

        code = summarize([])
        self.assertEqual(code, 1)

    def test_all_skip_exit_nonzero(self) -> None:
        from tools.live_http_suite.suite import TestOutcome, summarize

        code = summarize([TestOutcome(name="t", status="skip", detail="off")])
        self.assertEqual(code, 1)

    def test_pass_exit_zero(self) -> None:
        from tools.live_http_suite.suite import TestOutcome, summarize

        code = summarize([TestOutcome(name="t", status="pass", detail="ok")])
        self.assertEqual(code, 0)


def _dropped_headers(*, stream: bool = False) -> dict[str, str]:
    headers = {"x-omni-dropped": "tool_choice"}
    if stream:
        headers["Content-Type"] = "text/event-stream"
    else:
        headers["Content-Type"] = "application/json"
    return headers


def _nonstream_tool_body(
    *,
    name: str = "report_nonce",
    arguments: Any = "{}",
    finish: str = "tool_calls",
    content: Any = None,
) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    ],
                },
                "finish_reason": finish,
            }
        ]
    }


def _nonstream_text_body(
    content: Any = "plain answer",
    finish: str = "stop",
    *,
    error: Any = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish,
            }
        ]
    }
    if error is not None:
        body["error"] = error
    return body


def _turn2_body(text: str) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ]
    }


def _stream_tool_sse(
    *,
    name: str = "get_weather",
    arguments: str = '{"city":"Paris"}',
    finish: str = "tool_calls",
    done: bool = True,
    error: bool = False,
    include_id: bool = True,
    extra_finish: str | None = None,
) -> str:
    call: dict[str, Any] = {
        "index": 0,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }
    if include_id:
        call["id"] = "c1"
    parts = []
    if error:
        parts.append('data: {"error":{"message":"boom"}}\n\n')
    parts.append(
        "data: "
        + json.dumps(
            {
                "choices": [
                    {
                        "delta": {"tool_calls": [call]},
                        "finish_reason": None,
                    }
                ]
            }
        )
        + "\n\n"
    )
    parts.append(
        "data: "
        + json.dumps({"choices": [{"delta": {}, "finish_reason": finish}]})
        + "\n\n"
    )
    if extra_finish is not None:
        parts.append(
            "data: "
            + json.dumps({"choices": [{"delta": {}, "finish_reason": extra_finish}]})
            + "\n\n"
        )
    if done:
        parts.append("data: [DONE]\n\n")
    return "".join(parts)


def _stream_text_sse(
    content: str = "plain answer",
    finish: str = "stop",
    *,
    done: bool = True,
    error: bool = False,
) -> str:
    parts = []
    if error:
        parts.append('data: {"error":{"message":"boom"}}\n\n')
    parts.append(
        "data: "
        + json.dumps(
            {
                "choices": [
                    {
                        "delta": {"content": content},
                        "finish_reason": None,
                    }
                ]
            }
        )
        + "\n\n"
    )
    parts.append(
        "data: "
        + json.dumps({"choices": [{"delta": {}, "finish_reason": finish}]})
        + "\n\n"
    )
    if done:
        parts.append("data: [DONE]\n\n")
    return "".join(parts)


class ClaudeNamedToolOracleTests(unittest.TestCase):
    """Both branches and the three rejections call oracle_claude_named_tool."""

    def test_nonstream_tool_call_branch_echoes_nonce(self) -> None:
        body = _nonstream_tool_body()
        pending = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            body,
            expected_name="report_nonce",
        )
        self.assertFalse(pending.ok)
        self.assertTrue(pending.needs_turn2)
        self.assertEqual(pending.tool_calls[0]["function"]["name"], "report_nonce")
        done = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            body,
            expected_name="report_nonce",
            nonce="84729103",
            turn2_status=200,
            turn2_body=_turn2_body("84729103"),
        )
        self.assertTrue(done.ok, done.reason)
        self.assertFalse(done.needs_turn2)
        as_dict = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            _nonstream_tool_body(arguments={"note": "x"}),
            expected_name="report_nonce",
            nonce="84729103",
            turn2_status=200,
            turn2_body=_turn2_body("84729103"),
        )
        self.assertTrue(as_dict.ok, as_dict.reason)

    def test_nonstream_text_branch_skips_turn2(self) -> None:
        result = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            _nonstream_text_body("The weather is fair."),
            expected_name="report_nonce",
        )
        self.assertTrue(result.ok, result.reason)
        self.assertFalse(result.needs_turn2)

    def test_stream_tool_call_branch_echoes_nonce(self) -> None:
        raw = _stream_tool_sse()
        pending = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            raw,
            expected_name="get_weather",
            stream=True,
        )
        self.assertFalse(pending.ok)
        self.assertTrue(pending.needs_turn2)
        self.assertEqual(pending.tool_calls[0]["id"], "c1")
        args = json.loads(pending.tool_calls[0]["function"]["arguments"])
        self.assertEqual(args, {"city": "Paris"})
        done = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            raw,
            expected_name="get_weather",
            stream=True,
            nonce="84729103",
            turn2_status=200,
            turn2_body=_turn2_body("nonce 84729103"),
        )
        self.assertTrue(done.ok, done.reason)
        no_done = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            _stream_tool_sse(done=False),
            expected_name="get_weather",
            stream=True,
        )
        self.assertFalse(no_done.ok)
        self.assertIn("[DONE]", no_done.reason)
        self.assertFalse(no_done.needs_turn2)
        wrong_finish = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            _stream_tool_sse(finish="stop"),
            expected_name="get_weather",
            stream=True,
        )
        self.assertFalse(wrong_finish.ok)
        self.assertIn("tool_calls", wrong_finish.reason)
        self.assertFalse(wrong_finish.needs_turn2)
        later_stop = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            _stream_tool_sse(extra_finish="stop"),
            expected_name="get_weather",
            stream=True,
        )
        self.assertFalse(later_stop.ok)
        self.assertIn("tool_calls", later_stop.reason)
        self.assertFalse(later_stop.needs_turn2)

    def test_stream_text_branch_skips_turn2(self) -> None:
        result = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            _stream_text_sse("It is sunny."),
            expected_name="get_weather",
            stream=True,
        )
        self.assertTrue(result.ok, result.reason)
        self.assertFalse(result.needs_turn2)

    def test_200_without_tool_choice_header_fails(self) -> None:
        for stream, body in (
            (False, _nonstream_text_body("hello")),
            (True, _stream_text_sse("hello")),
        ):
            result = O.oracle_claude_named_tool(
                200,
                {"Content-Type": "text/event-stream" if stream else "application/json"},
                body,
                expected_name="report_nonce",
                stream=stream,
            )
            self.assertFalse(result.ok, result.reason)
            self.assertIn("x-omni-dropped", result.reason)
            self.assertFalse(result.needs_turn2)

    def test_200_dropped_header_without_tool_choice_token_fails(self) -> None:
        result = O.oracle_claude_named_tool(
            200,
            {"x-omni-dropped": "max_tokens", "Content-Type": "application/json"},
            _nonstream_tool_body(),
            expected_name="report_nonce",
            nonce="84729103",
            turn2_status=200,
            turn2_body=_turn2_body("84729103"),
        )
        self.assertFalse(result.ok)
        self.assertIn("tool_choice", result.reason)

    def test_empty_text_without_tool_call_fails(self) -> None:
        nonstream = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            _nonstream_text_body("   "),
            expected_name="report_nonce",
        )
        self.assertFalse(nonstream.ok)
        self.assertIn("empty text", nonstream.reason)
        stream = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            _stream_text_sse(""),
            expected_name="get_weather",
            stream=True,
        )
        self.assertFalse(stream.ok)
        self.assertIn("empty text", stream.reason)

    def test_skipped_turn2_when_tool_call_present_fails(self) -> None:
        nonstream = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            _nonstream_tool_body(),
            expected_name="report_nonce",
            turn2_body=None,
        )
        self.assertFalse(nonstream.ok)
        self.assertIn("skipped turn-2", nonstream.reason)
        self.assertFalse(nonstream.needs_turn2)
        stream = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            _stream_tool_sse(),
            expected_name="get_weather",
            stream=True,
            turn2_body=None,
        )
        self.assertFalse(stream.ok)
        self.assertIn("skipped turn-2", stream.reason)

    def test_tool_call_rejects_bad_arguments_and_finish(self) -> None:
        bad_args = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            _nonstream_tool_body(arguments="[1]"),
            expected_name="report_nonce",
            nonce="84729103",
            turn2_status=200,
            turn2_body=_turn2_body("84729103"),
        )
        self.assertFalse(bad_args.ok)
        self.assertIn("object", bad_args.reason)
        self.assertFalse(bad_args.needs_turn2)
        bad_finish = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            _nonstream_tool_body(finish="stop"),
            expected_name="report_nonce",
        )
        self.assertFalse(bad_finish.ok)
        self.assertIn("tool_calls", bad_finish.reason)
        self.assertFalse(bad_finish.needs_turn2)

    def test_text_branch_rejects_wrong_finish_and_error(self) -> None:
        wrong = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            _nonstream_text_body("hello", finish="length"),
            expected_name="report_nonce",
        )
        self.assertFalse(wrong.ok)
        self.assertIn("stop", wrong.reason)
        errored = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            _nonstream_text_body("hello", error={"message": "boom"}),
            expected_name="report_nonce",
        )
        self.assertFalse(errored.ok)
        self.assertIn("error", errored.reason)
        stream_error = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            _stream_text_sse("hello", error=True),
            expected_name="get_weather",
            stream=True,
        )
        self.assertFalse(stream_error.ok)
        self.assertIn("error", stream_error.reason)
        missing_done = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            _stream_text_sse("hello", done=False),
            expected_name="get_weather",
            stream=True,
        )
        self.assertFalse(missing_done.ok)
        self.assertIn("[DONE]", missing_done.reason)
        # Payload after the sentinel is invisible to a client that stops there.
        early_done = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            "data: [DONE]\n\n" + _stream_text_sse("hello"),
            expected_name="get_weather",
            stream=True,
        )
        self.assertFalse(early_done.ok)
        self.assertIn("[DONE]", early_done.reason)
        # event:error whose data is the [DONE] sentinel is still an error frame.
        error_done = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            _stream_text_sse("hello", done=False) + "event: error\ndata: [DONE]\n\n",
            expected_name="get_weather",
            stream=True,
        )
        self.assertFalse(error_done.ok)
        self.assertIn("error", error_done.reason)

    def test_every_tool_call_must_match(self) -> None:
        body = _nonstream_tool_body()
        body["choices"][0]["message"]["tool_calls"].append(
            {
                "id": "c2",
                "type": "function",
                "function": {"name": "other_tool", "arguments": "[1]"},
            }
        )
        bad = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            body,
            expected_name="report_nonce",
            nonce="84729103",
            turn2_status=200,
            turn2_body=_turn2_body("84729103"),
        )
        self.assertFalse(bad.ok)
        self.assertIn("other_tool", bad.reason)
        self.assertFalse(bad.needs_turn2)
        raw = (
            "data: "
            + json.dumps(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "c1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city":"Paris"}',
                                        },
                                    },
                                    {
                                        "index": 1,
                                        "id": "c2",
                                        "type": "function",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": "[1]",
                                        },
                                    },
                                ]
                            },
                            "finish_reason": None,
                        }
                    ]
                }
            )
            + "\n\n"
            + 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
            + "data: [DONE]\n\n"
        )
        stream_bad = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            raw,
            expected_name="get_weather",
            stream=True,
            nonce="84729103",
            turn2_status=200,
            turn2_body=_turn2_body("84729103"),
        )
        self.assertFalse(stream_bad.ok)
        self.assertIn("object", stream_bad.reason)
        self.assertFalse(stream_bad.needs_turn2)

    def test_non_list_tool_calls_and_bad_stream_entry_fail(self) -> None:
        body = _nonstream_text_body("hello")
        body["choices"][0]["message"]["tool_calls"] = {
            "id": "c1",
            "type": "function",
            "function": {"name": "report_nonce", "arguments": "{}"},
        }
        bare = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            body,
            expected_name="report_nonce",
        )
        self.assertFalse(bare.ok)
        self.assertIn("not a list", bare.reason)
        self.assertFalse(bare.needs_turn2)
        raw = _stream_tool_sse().replace(
            '"tool_calls": [',
            '"tool_calls": [null, ',
            1,
        )
        dropped = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            raw,
            expected_name="get_weather",
            stream=True,
            nonce="84729103",
            turn2_status=200,
            turn2_body=_turn2_body("84729103"),
        )
        self.assertFalse(dropped.ok, dropped.reason)
        self.assertIn("malformed", dropped.reason)
        nan = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            _nonstream_tool_body(arguments='{"n": NaN}'),
            expected_name="report_nonce",
            nonce="84729103",
            turn2_status=200,
            turn2_body=_turn2_body("84729103"),
        )
        self.assertFalse(nan.ok, nan.reason)
        self.assertFalse(nan.needs_turn2)

    def test_bare_tool_delta_index_conflict_and_overflow_number(self) -> None:
        # A single object in delta.tool_calls is not a call list. Text and
        # stop must not hide it.
        bare = (
            "data: "
            + json.dumps(
                {
                    "choices": [
                        {
                            "delta": {
                                "content": "hello",
                                "tool_calls": {
                                    "index": 0,
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "wrong",
                                        "arguments": "[1]",
                                    },
                                },
                            },
                            "finish_reason": None,
                        }
                    ]
                }
            )
            + "\n\n"
            + 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            + "data: [DONE]\n\n"
        )
        bare_result = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            bare,
            expected_name="get_weather",
            stream=True,
        )
        self.assertFalse(bare_result.ok, bare_result.reason)
        self.assertIn("malformed", bare_result.reason)
        self.assertFalse(bare_result.needs_turn2)

        def two_deltas(second_call: dict) -> str:
            first = {
                "index": 0,
                "id": "c1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": ""},
            }
            frames = []
            for call in (first, second_call):
                frames.append(
                    "data: "
                    + json.dumps(
                        {
                            "choices": [
                                {
                                    "delta": {"tool_calls": [call]},
                                    "finish_reason": None,
                                }
                            ]
                        }
                    )
                    + "\n\n"
                )
            frames.append(
                'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
            )
            frames.append("data: [DONE]\n\n")
            return "".join(frames)

        renamed = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            two_deltas(
                {
                    "index": 0,
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "other_tool", "arguments": "{}"},
                }
            ),
            expected_name="get_weather",
            stream=True,
            nonce="84729103",
            turn2_status=200,
            turn2_body=_turn2_body("84729103"),
        )
        self.assertFalse(renamed.ok, renamed.reason)
        self.assertIn("malformed", renamed.reason)
        self.assertFalse(renamed.needs_turn2)

        changed_id = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            two_deltas(
                {
                    "index": 0,
                    "id": "c2",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"Paris"}',
                    },
                }
            ),
            expected_name="get_weather",
            stream=True,
            nonce="84729103",
            turn2_status=200,
            turn2_body=_turn2_body("84729103"),
        )
        self.assertFalse(changed_id.ok, changed_id.reason)
        self.assertIn("malformed", changed_id.reason)
        self.assertFalse(changed_id.needs_turn2)

        # The same id and name on a later delta is a normal split stream.
        split = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            two_deltas(
                {
                    "index": 0,
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"Paris"}',
                    },
                }
            ),
            expected_name="get_weather",
            stream=True,
        )
        self.assertTrue(split.needs_turn2, split.reason)

        # 1e400 is valid JSON. Python may turn it into inf. Do not reject it.
        huge = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            _nonstream_tool_body(arguments='{"n":1e400}'),
            expected_name="report_nonce",
        )
        self.assertTrue(huge.needs_turn2, huge.reason)

    def test_bad_argument_fragment_nan_object_and_huge_int(self) -> None:
        def frames(*calls: dict) -> str:
            parts = []
            for call in calls:
                parts.append(
                    "data: "
                    + json.dumps(
                        {
                            "choices": [
                                {
                                    "delta": {"tool_calls": [call]},
                                    "finish_reason": None,
                                }
                            ]
                        }
                    )
                    + "\n\n"
                )
            parts.append(
                'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
            )
            parts.append("data: [DONE]\n\n")
            return "".join(parts)

        mixed = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            frames(
                {
                    "index": 0,
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                },
                {
                    "index": 0,
                    "function": {"arguments": [1]},
                },
            ),
            expected_name="get_weather",
            stream=True,
            nonce="84729103",
            turn2_status=200,
            turn2_body=_turn2_body("84729103"),
        )
        self.assertFalse(mixed.ok, mixed.reason)
        self.assertIn("malformed", mixed.reason)
        self.assertFalse(mixed.needs_turn2)

        # null is an empty fragment. The later string is the arguments.
        null_frag = O.oracle_claude_named_tool(
            200,
            _dropped_headers(stream=True),
            frames(
                {
                    "index": 0,
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": None},
                },
                {
                    "index": 0,
                    "function": {"arguments": '{"city":"Paris"}'},
                },
            ),
            expected_name="get_weather",
            stream=True,
        )
        self.assertTrue(null_frag.needs_turn2, null_frag.reason)

        nan_obj = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            _nonstream_tool_body(arguments={"n": float("nan")}),
            expected_name="report_nonce",
            nonce="84729103",
            turn2_status=200,
            turn2_body=_turn2_body("84729103"),
        )
        self.assertFalse(nan_obj.ok, nan_obj.reason)
        self.assertFalse(nan_obj.needs_turn2)

        wide = "{" + '"n":' + ("9" * 4301) + "}"
        try:
            huge_int = O.oracle_claude_named_tool(
                200,
                _dropped_headers(),
                _nonstream_tool_body(arguments=wide),
                expected_name="report_nonce",
            )
        except (json.JSONDecodeError, ValueError) as e:
            self.fail(f"oracle raised {type(e).__name__}: {e}")
        self.assertFalse(huge_int.ok, huge_int.reason)
        self.assertFalse(huge_int.needs_turn2)

    def test_missing_nonstream_id_still_needs_turn2(self) -> None:
        body = _nonstream_tool_body()
        del body["choices"][0]["message"]["tool_calls"][0]["id"]
        pending = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            body,
            expected_name="report_nonce",
        )
        self.assertTrue(pending.needs_turn2, pending.reason)
        self.assertNotIn("id", pending.tool_calls[0])

    def test_turn2_must_echo_nonce(self) -> None:
        missed = O.oracle_claude_named_tool(
            200,
            _dropped_headers(),
            _nonstream_tool_body(),
            expected_name="report_nonce",
            nonce="84729103",
            turn2_status=200,
            turn2_body=_turn2_body("no digits here"),
        )
        self.assertFalse(missed.ok)
        self.assertIn("nonce", missed.reason)


class ClaudeNamedToolSuiteTests(unittest.TestCase):
    """Live test methods call the shipped pass rule. No network."""

    def _suite(self, responses: list) -> tuple[Any, Any]:
        from tools.live_http_suite.client import HttpResponse
        from tools.live_http_suite.config import DEFAULT_CLAUDE_MODEL, SuiteConfig
        from tools.live_http_suite.suite import LiveHttpSuite

        class FakeClient:
            def __init__(self) -> None:
                self.posts: list[dict] = []
                self._left = list(responses)

            def get_json(self, path: str) -> HttpResponse:  # noqa: ARG002
                return HttpResponse(
                    200,
                    {"Content-Type": "application/json"},
                    json.dumps({"data": [{"id": DEFAULT_CLAUDE_MODEL}]}),
                )

            def post_json(self, path: str, body: dict, *, headers=None, retry: bool = True):  # noqa: ANN001, ARG002
                self.posts.append(body)
                if not self._left:
                    raise AssertionError(f"unexpected POST {path}")
                nxt = self._left.pop(0)
                if callable(nxt):
                    nxt = nxt(body)
                return nxt

        client = FakeClient()
        return LiveHttpSuite(SuiteConfig(), client=client), client

    def test_nonstream_text_branch_does_not_post_turn2(self) -> None:
        from tools.live_http_suite.client import HttpResponse

        suite, client = self._suite(
            [
                HttpResponse(
                    200,
                    _dropped_headers(),
                    json.dumps(_nonstream_text_body("I will answer in text.")),
                )
            ]
        )
        suite.test_claude_tool_loop_nonstream()
        self.assertEqual(len(client.posts), 1)

    def test_nonstream_tool_branch_requires_nonce_echo(self) -> None:
        from tools.live_http_suite.client import HttpResponse
        from tools.live_http_suite.suite import SuiteFailure

        def turn2(body: dict) -> HttpResponse:
            nonce = body["messages"][-1]["content"].split("nonce=", 1)[1].split(".", 1)[0]
            return HttpResponse(
                200,
                {"Content-Type": "application/json"},
                json.dumps(_turn2_body(nonce)),
            )

        suite, client = self._suite(
            [
                HttpResponse(200, _dropped_headers(), json.dumps(_nonstream_tool_body())),
                turn2,
            ]
        )
        suite.test_claude_tool_loop_nonstream()
        self.assertEqual(len(client.posts), 2)
        self.assertEqual(client.posts[1]["tool_choice"], "none")

        bad, _bad_client = self._suite(
            [
                HttpResponse(200, _dropped_headers(), json.dumps(_nonstream_tool_body())),
                HttpResponse(
                    200,
                    {"Content-Type": "application/json"},
                    json.dumps(_turn2_body("not the nonce")),
                ),
            ]
        )
        with self.assertRaises(SuiteFailure) as caught:
            bad.test_claude_tool_loop_nonstream()
        self.assertIn("nonce", str(caught.exception))

    def test_stream_text_and_tool_branches(self) -> None:
        from tools.live_http_suite.client import HttpResponse
        from tools.live_http_suite.suite import SuiteFailure

        text_suite, text_client = self._suite(
            [
                HttpResponse(
                    200,
                    _dropped_headers(stream=True),
                    _stream_text_sse("Sunny, no tool call."),
                )
            ]
        )
        text_suite.test_stream_forced_tool()
        self.assertEqual(len(text_client.posts), 1)
        self.assertTrue(text_client.posts[0]["stream"])

        def turn2(body: dict) -> HttpResponse:
            nonce = body["messages"][-1]["content"].split("nonce=", 1)[1].split(".", 1)[0]
            return HttpResponse(
                200,
                {"Content-Type": "application/json"},
                json.dumps(_turn2_body(nonce)),
            )

        tool_suite, tool_client = self._suite(
            [
                HttpResponse(200, _dropped_headers(stream=True), _stream_tool_sse()),
                turn2,
            ]
        )
        tool_suite.test_stream_forced_tool()
        self.assertEqual(len(tool_client.posts), 2)

        bad, bad_client = self._suite(
            [
                HttpResponse(200, _dropped_headers(stream=True), _stream_tool_sse()),
                HttpResponse(
                    200,
                    {"Content-Type": "application/json"},
                    json.dumps(_turn2_body("not the nonce")),
                ),
            ]
        )
        with self.assertRaises(SuiteFailure) as caught:
            bad.test_stream_forced_tool()
        self.assertIn("nonce", str(caught.exception))
        self.assertEqual(len(bad_client.posts), 2)

    def test_turn2_answers_every_call_and_stringifies_arguments(self) -> None:
        from tools.live_http_suite.client import HttpResponse

        body = _nonstream_tool_body(arguments={"city": "Paris"})
        second = {
            "id": "c2",
            "type": "function",
            "function": {"name": "report_nonce", "arguments": {"note": "y"}},
        }
        body["choices"][0]["message"]["tool_calls"].append(second)

        def turn2(posted: dict) -> HttpResponse:
            nonce = posted["messages"][-1]["content"].split("nonce=", 1)[1].split(".", 1)[0]
            return HttpResponse(
                200,
                {"Content-Type": "application/json"},
                json.dumps(_turn2_body(nonce)),
            )

        suite, client = self._suite(
            [
                HttpResponse(200, _dropped_headers(), json.dumps(body)),
                turn2,
            ]
        )
        suite.test_claude_tool_loop_nonstream()
        messages = client.posts[1]["messages"]
        assistant = messages[1]
        self.assertEqual(
            [call["function"]["arguments"] for call in assistant["tool_calls"]],
            ['{"city": "Paris"}', '{"note": "y"}'],
        )
        tool_msgs = [msg for msg in messages if msg["role"] == "tool"]
        self.assertEqual(
            [msg["tool_call_id"] for msg in tool_msgs],
            [call["id"] for call in assistant["tool_calls"]],
        )
        self.assertEqual(tool_msgs[0]["tool_call_id"], "c1")
        self.assertEqual(tool_msgs[1]["tool_call_id"], "c2")

    def test_stream_turn2_fills_missing_tool_call_id(self) -> None:
        from tools.live_http_suite.client import HttpResponse

        def turn2(posted: dict) -> HttpResponse:
            nonce = posted["messages"][-1]["content"].split("nonce=", 1)[1].split(".", 1)[0]
            return HttpResponse(
                200,
                {"Content-Type": "application/json"},
                json.dumps(_turn2_body(nonce)),
            )

        suite, client = self._suite(
            [
                HttpResponse(
                    200,
                    _dropped_headers(stream=True),
                    _stream_tool_sse(include_id=False),
                ),
                turn2,
            ]
        )
        suite.test_stream_forced_tool()
        assistant = client.posts[1]["messages"][1]
        tool_msg = client.posts[1]["messages"][2]
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_nonce_1")
        self.assertEqual(tool_msg["tool_call_id"], "call_nonce_1")

    def test_filled_ids_do_not_collide(self) -> None:
        from tools.live_http_suite.client import HttpResponse

        body = _nonstream_tool_body()
        body["choices"][0]["message"]["tool_calls"][0]["id"] = "call_nonce_1"
        second = {
            "type": "function",
            "function": {"name": "report_nonce", "arguments": "{}"},
        }
        body["choices"][0]["message"]["tool_calls"].append(second)

        def turn2(posted: dict) -> HttpResponse:
            nonce = posted["messages"][-1]["content"].split("nonce=", 1)[1].split(".", 1)[0]
            return HttpResponse(
                200,
                {"Content-Type": "application/json"},
                json.dumps(_turn2_body(nonce)),
            )

        suite, client = self._suite(
            [HttpResponse(200, _dropped_headers(), json.dumps(body)), turn2]
        )
        suite.test_claude_tool_loop_nonstream()
        assistant_calls = client.posts[1]["messages"][1]["tool_calls"]
        tool_ids = [
            msg["tool_call_id"]
            for msg in client.posts[1]["messages"]
            if msg["role"] == "tool"
        ]
        ids = [call["id"] for call in assistant_calls]
        self.assertEqual(ids, ["call_nonce_1", "call_nonce_2"])
        self.assertEqual(tool_ids, ids)
        self.assertEqual(len(set(ids)), 2)


if __name__ == "__main__":
    unittest.main()
