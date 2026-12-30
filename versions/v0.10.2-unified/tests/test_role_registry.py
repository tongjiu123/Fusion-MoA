import json
import re
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from fusion_unified.role_registry import (
    CapabilityRoleRegistry, ProbeStatus, RoleCallResult, RoleEndpointSpec,
    RoleUnavailable, from_config_dict, from_config_file, parse_gateway_health,
    parse_prometheus_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
MAIN = RoleEndpointSpec("main", traffic_class="foreground")
REVIEW = RoleEndpointSpec("review", probe_kind="prometheus_vllm", idle_only=True)
CHAT = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 1}}
MESSAGES = [{"role": "user", "content": "task"}]


def invoke(registry, role="critic", **options):
    params = dict(prompt_tokens_est=20, max_tokens=5, optional=True, deadline=time.monotonic() + 2)
    params.update(options)
    return registry.invoke(role, MESSAGES, **params)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.transport = Mock(return_value=CHAT)
        self.probe = Mock(return_value=ProbeStatus(0, 0, 0.1))

    def registry(self, *specs, **kw):
        roles = {"primary_writer": [MAIN], "critic": list(specs)}
        return CapabilityRoleRegistry(roles, self.transport, self.probe, **kw)

    def test_sorted_capacity_before_probe_and_output_reserve(self):
        small = replace(REVIEW, priority=1, max_context_tokens=24)
        capped = replace(REVIEW, priority=2, max_output_tokens=4, max_context_tokens=25)
        fit = RoleEndpointSpec("fits", priority=3, max_context_tokens=25)
        large = RoleEndpointSpec("large", priority=4, max_context_tokens=100)
        reg = self.registry(large, capped, fit, small)
        self.assertEqual(reg.max_context_for("critic"), 100)
        result = invoke(reg)
        self.assertEqual(result.endpoint_id, "fits")
        self.assertTrue(result.degraded)
        self.assertEqual(result.usage, CHAT["usage"])
        self.assertIsNone(invoke(reg, prompt_tokens_est=96))
        self.probe.assert_not_called()
        self.transport.assert_called_once()

    def test_single_model_required_fallback_optional_roles_absent(self):
        reg = from_config_dict({"roles": {"primary_writer": [{"endpoint_id": "writer",
                               "traffic_class": "foreground"}], "synthesizer": []}},
                               transport=self.transport)
        for role in ("planner", "critic", "auditor"):
            self.assertIsNone(invoke(reg, role))
            self.assertIsNone(reg.max_context_for(role))
        self.transport.assert_not_called()
        for role in ("long_reader", "synthesizer"):
            self.assertEqual(reg.max_context_for(role), MAIN.max_context_tokens)
            result = invoke(reg, role, optional=False)
            self.assertTrue(result.degraded)
            self.assertEqual((role, "writer"), (result.role, result.endpoint_id))
            self.assertEqual(self.transport.call_args.args[2]["X-Fusion-Traffic-Class"], "background")
        invoke(reg, "primary_writer", optional=False)
        self.assertEqual(self.transport.call_args.args[2]["X-Fusion-Traffic-Class"], "foreground")
        with self.assertRaises(RoleUnavailable):
            invoke(reg, "primary_writer", optional=False, prompt_tokens_est=MAIN.max_context_tokens)

    def test_prometheus_both_aliases_and_multi_replica(self):
        text = """# ignored
vllm:num_requests_running{replica="a"} 0.0
vllm:num_requests_running{replica="b"} 1e0 123
vllm:num_requests_waiting 0
vllm:gpu_cache_usage_perc 0.4"""
        self.assertEqual(parse_prometheus_metrics(text), ProbeStatus(1, 0, 0.4))
        self.probe.return_value = text + "\nvllm:kv_cache_usage_perc 0.7"
        reg = self.registry(replace(REVIEW, idle_only=False))
        self.assertIsNone(invoke(reg))
        self.transport.assert_not_called()

    def test_strict_idle_gate_and_ttl_cache(self):
        now = [0]
        self.probe.side_effect = [ProbeStatus(0, 0), ProbeStatus(1, 0), ProbeStatus(0, 1)]
        reg = self.registry(REVIEW, clock=lambda: now[0])
        self.assertIsNotNone(invoke(reg))
        now[0] = 1.99
        self.assertIsNotNone(invoke(reg))
        now[0] = 2
        self.assertIsNone(invoke(reg))
        now[0] = 4
        self.assertIsNone(invoke(reg))
        self.assertEqual(self.probe.call_count, 3)
        self.assertEqual(self.transport.call_count, 2)

    def test_fail_closed_when_probe_is_unknown_invalid_or_unavailable(self):
        self.assertIsNone(invoke(self.registry(replace(REVIEW, probe_kind="none"))))
        self.probe.side_effect = ["vllm:num_requests_running 0", TimeoutError(),
                                  "num_requests_running NaN\nnum_requests_waiting 0"]
        for _ in range(3):
            self.assertIsNone(invoke(self.registry(REVIEW)))
        self.transport.assert_not_called()

    def test_cached_idle_probe_does_not_authorize_overlapping_borrowers(self):
        release = threading.Event()
        started = threading.Event()

        def hold(*args):
            started.set()
            release.wait(2)
            return CHAT

        self.transport.side_effect = hold
        reg = self.registry(REVIEW)
        current = threading.Thread(target=invoke, args=(reg,))
        current.start()
        try:
            self.assertTrue(started.wait(1))
            self.assertIsNone(invoke(reg))
            self.transport.assert_called_once()
        finally:
            release.set()
            current.join()

    def test_gateway_capacity_and_green_only(self):
        spec = replace(REVIEW, probe_kind="gateway_health", idle_only=False,
                       max_running_green=10, green_only=True)
        data = dict(active_requests=2, queued_requests=0, max_active=2)
        self.assertEqual(parse_gateway_health(json.dumps(data)), ProbeStatus(2, 0, max_active=2))
        self.probe.return_value = data
        self.assertIsNone(invoke(self.registry(spec), pool_tier="yellow"))
        self.probe.assert_not_called()
        self.assertIsNone(invoke(self.registry(spec)))
        self.probe.return_value = dict(data, active_requests=1)
        self.assertIsNotNone(invoke(self.registry(spec)))
        self.transport.assert_called_once()

    def test_reader_pool_cannot_borrow_protected_foreground_capacity(self):
        reg = from_config_file(ROOT / "configs" / "metax_c550_mapping.json",
                               transport=self.transport, probe_transport=self.probe)
        self.probe.return_value = ProbeStatus(1, 1)
        for tier in ("green", "yellow"):
            with self.assertRaises(RoleUnavailable):
                invoke(reg, "long_reader", pool_tier=tier, optional=False)
        self.transport.assert_not_called()
        self.assertEqual(invoke(reg, "synthesizer", optional=False).endpoint_id,
                         reg.roles["primary_writer"][0].endpoint_id)

    def test_cancel_and_expired_deadline_do_not_probe(self):
        reg = self.registry(REVIEW)
        cancel = threading.Event()
        cancel.set()
        self.assertIsNone(invoke(reg, cancel_token=cancel))
        with self.assertRaisesRegex(RoleUnavailable, "deadline"):
            invoke(reg, deadline=time.monotonic() - 1, optional=False)
        self.probe.assert_not_called()
        self.transport.assert_not_called()

    def test_hard_timeout_no_retry_even_for_noncooperative_transport(self):
        release = threading.Event()
        started = threading.Event()

        def block(spec, payload, headers, timeout):
            started.set()
            release.wait(2)
            return CHAT

        self.transport.side_effect = block
        reg = self.registry(replace(REVIEW, probe_kind="none", idle_only=False,
                                    timeout_seconds=0.05), MAIN)
        start = time.monotonic()
        try:
            self.assertIsNone(invoke(reg))
            self.assertTrue(started.is_set())
            self.assertLess(time.monotonic() - start, 1.0)
            self.transport.assert_called_once()
            self.assertLessEqual(self.transport.call_args.args[3], 0.051)
        finally:
            release.set()

    def test_required_failure_is_sanitized_and_not_retried(self):
        self.transport.side_effect = ValueError("untrusted upstream detail")
        reg = self.registry(REVIEW)
        with self.assertRaisesRegex(RoleUnavailable, "^upstream_unavailable$"):
            invoke(reg, optional=False)
        self.transport.assert_called_once()

    def test_strip_metadata_without_mutating_request_and_enforce_headers(self):
        spec = replace(REVIEW, strip_gateway_metadata=True)
        metadata = {"internal": "discard"}
        invoke(self.registry(spec), metadata=metadata, headers={"ignored": "value"},
               stop=["END"], response_format={"type": "json_object"})
        _, payload, headers, _ = self.transport.call_args.args
        self.assertNotIn("metadata", payload)
        self.assertEqual(metadata, {"internal": "discard"})
        self.assertEqual(payload["stop"], ["END"])
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(headers, {"X-Fusion-Over1M-No-Rescue": "1",
                                   "X-Fusion-Traffic-Class": "background"})

    def test_anthropic_contract_and_usage(self):
        reg = self.registry(replace(REVIEW, protocol="anthropic"))
        self.transport.return_value = {
            "content": [{"type": "tool_use", "name": "read", "id": "c", "input": {"n": 2}}],
            "stop_reason": "tool_use", "usage": {"input_tokens": 4, "output_tokens": 2,
                                                 "cache_read_input_tokens": 5}}
        messages = [{"role": "system", "content": "rules"}, *MESSAGES]
        result = reg.invoke("critic", messages, prompt_tokens_est=20, max_tokens=5,
                            deadline=time.monotonic() + 2, stop="END",
                            tools=[{"type": "function", "function": {"name": "read"}}],
                            tool_choice="required")
        _, payload, headers, _ = self.transport.call_args.args
        self.assertIn("anthropic-version", headers)
        self.assertEqual(payload["system"][0]["text"], "rules")
        self.assertEqual(messages[0]["content"], "rules")
        self.assertEqual(payload["tools"][0]["name"], "read")
        self.assertEqual(payload["tool_choice"]["type"], "any")
        self.assertEqual(payload["stop_sequences"], ["END"])
        self.assertEqual(result.finish_reason, "tool_calls")
        self.assertEqual(result.usage["total_tokens"], 11)
        self.assertEqual(json.loads(result.tool_calls[0]["function"]["arguments"]), {"n": 2})

    def test_default_http_client_with_stubbed_wire(self):
        spec = replace(REVIEW, base_url="https://example.invalid/v1", probe_kind="gateway_health")
        reg = CapabilityRoleRegistry({"primary_writer": [spec]})
        with patch("fusion_unified.role_registry.http.client.HTTPSConnection") as factory:
            response = factory.return_value.getresponse.return_value
            response.status = 200
            response.read.side_effect = [json.dumps(dict(active_requests=0, queued_requests=0,
                                                          max_active=2)).encode(), json.dumps(CHAT).encode()]
            result = invoke(reg, "primary_writer")
            self.assertIsInstance(result, RoleCallResult)
            self.assertEqual(result.content, "ok")
            calls = factory.return_value.request.call_args_list
            self.assertEqual([call.args[:2] for call in calls],
                             [("GET", "/health"), ("POST", "/v1/chat/completions")])
            self.assertEqual(factory.return_value.close.call_count, 2)

    def test_config_examples(self):
        for name in ("single_model_overflow_off", "generic_heterogeneous", "metax_c550_mapping"):
            reg = from_config_file(ROOT / "configs" / f"{name}.json", transport=self.transport,
                                   probe_transport=self.probe)
            self.assertTrue(reg.max_context_for("primary_writer"))
            self.assertTrue(reg.max_context_for("long_reader"))
            self.assertTrue(reg.max_context_for("synthesizer"))

    def test_no_embedded_deployment_actor_or_network_address(self):
        pattern = re.compile(r"\bD\d+\b|\b(?:\d{1,3}\.){3}\d{1,3}\b|https?://[^\s]+:\d+")
        for source in (ROOT / "fusion_unified").glob("*.py"):
            self.assertNotRegex(source.read_text(encoding="utf-8"), pattern, msg=source.name)
