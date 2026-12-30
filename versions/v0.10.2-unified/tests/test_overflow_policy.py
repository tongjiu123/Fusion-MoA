import itertools
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fusion_unified.overflow_policy import (
    DeploymentOverflowConfig, RequestOverflowDirective, TenantOverflowPolicy,
    build_anthropic_error_body, build_error_body, build_openai_error_body,
    build_response_headers, parse_request_directive, read_switch_file,
    resolve_overflow_policy,
)


class AdmissionTests(unittest.TestCase):
    deployment = DeploymentOverflowConfig(enabled=True, native_context_limit=100)
    tenant = TenantOverflowPolicy()
    request = RequestOverflowDirective()

    def test_three_level_truth_table(self):
        for enabled, allow, opt_in, requested, mode in itertools.product(
            (False, True), (False, True), (False, True),
            (None, False, True), (None, "off", "auto", "mapreduce", "rlm", "hybrid")
        ):
            with self.subTest(deploy=enabled, tenant=allow, default=opt_in,
                              requested=requested, mode=mode):
                result = resolve_overflow_policy(
                    101, replace(self.deployment, enabled=enabled),
                    replace(self.tenant, allow_overflow=allow, default_opt_in=opt_in),
                    RequestOverflowDirective(requested, mode), "green", 0,
                )
                reason = next((code for rejected, code in [
                    (not enabled, "overflow_disabled"),
                    (not allow, "overflow_forbidden_for_tenant"),
                    (requested is False or mode == "off", "overflow_opted_out"),
                    (not opt_in and requested is not True, "overflow_opt_in_required"),
                ] if rejected), "")
                self.assertEqual(result.reject_code, reason)
                self.assertEqual(result.admitted, not reason)
                self.assertEqual(result.mode, "off" if reason else mode or "auto")
                if reason:
                    self.assertEqual(result.effective_deadline_seconds, 0)
                    self.assertEqual(result.effective_max_fanout, 0)
                    self.assertFalse(result.allow_moa_advisors)

    def test_native_boundary_and_disabled_short_circuit_before_file_io(self):
        with patch("fusion_unified.overflow_policy.read_switch_file",
                   side_effect=AssertionError("unexpected file access")):
            for size in (0, 99, 100):
                result = resolve_overflow_policy(
                    size, replace(self.deployment, switch_file="unused"),
                    replace(self.tenant, allow_overflow=False),
                    RequestOverflowDirective(False, "off"), "red", 999,
                )
                self.assertTrue(result.admitted)
                self.assertEqual(result.mode, "off")
                self.assertEqual(result.effective_max_fanout, 0)
                self.assertEqual(build_response_headers(result)["X-Fusion-Context-Path"], "native")
            result = resolve_overflow_policy(
                1_048_577, DeploymentOverflowConfig(), self.tenant,
                RequestOverflowDirective(True, "hybrid"), "green", 0,
            )
            self.assertEqual(result.reject_code, "overflow_disabled")

    def test_hot_switch_uncached_and_fail_closed(self):
        self.assertIsNone(read_switch_file(None))
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            path = Path(folder) / "switch"
            deploy = replace(self.deployment, switch_file=str(path))
            self.assertEqual(read_switch_file(path), "off")
            for contents, mode in [(b"off", "off"), (b" AUTO\n", "auto"), (b"rlm", "rlm"),
                                   (b"mapreduce", "mapreduce"), (b"hybrid", "hybrid"),
                                   (b"", "off"), (b"invalid", "off"), (b"\xff", "off"),
                                   (b"auto" + b" " * 128, "off"), (b"off", "off")]:
                path.write_bytes(contents)
                result = resolve_overflow_policy(
                    101, deploy, self.tenant, RequestOverflowDirective(True))
                self.assertEqual(result.mode, mode)
                self.assertEqual(result.admitted, mode != "off")
            self.assertEqual(resolve_overflow_policy(
                101, deploy, self.tenant, RequestOverflowDirective(True, "rlm")
            ).reject_code, "overflow_disabled")

    def test_both_token_limits_and_rejection_order(self):
        for platform, tenant in [(150, 200), (200, 150)]:
            deploy = replace(self.deployment, hard_max_virtual_tokens=platform)
            policy = replace(self.tenant, max_virtual_tokens=tenant)
            self.assertTrue(resolve_overflow_policy(150, deploy, policy, self.request).admitted)
            self.assertEqual(resolve_overflow_policy(
                151, deploy, policy, self.request, "red", 50
            ).reject_code, "overflow_exceeds_virtual_limit")
            self.assertEqual(resolve_overflow_policy(
                151, deploy, policy, RequestOverflowDirective(False), "red", 50
            ).reject_code, "overflow_opted_out")

    def test_pool_shedding_and_fanout(self):
        for tier, cap in [("green", 4), ("yellow", 2)]:
            for count in (0, cap - 1, cap, cap + 1):
                result = resolve_overflow_policy(
                    101, self.deployment, self.tenant, self.request, tier, count)
                self.assertEqual(result.admitted, count < cap)
                self.assertEqual(result.reject_code, "" if count < cap else "overflow_busy")
                self.assertEqual(result.effective_max_fanout, cap if count < cap else 0)
                self.assertEqual(result.allow_moa_advisors, tier == "green" and count < cap)
        for count in (0, 9):
            self.assertEqual(resolve_overflow_policy(
                101, self.deployment, self.tenant, self.request, "red", count
            ).reject_code, "overflow_pool_busy_shed")
        for green, expected in [(2, 1), (6, 2), (12, 2)]:
            deploy = replace(self.deployment, max_concurrent_green=green,
                             max_concurrent_yellow=5, shed_on_red_tier=False)
            for tier in ("yellow", "red"):
                result = resolve_overflow_policy(101, deploy, self.tenant, self.request, tier, 1)
                self.assertEqual(result.effective_max_fanout, expected)
                self.assertFalse(result.allow_moa_advisors)

    def test_mode_deadline_and_advisor_ceilings(self):
        restricted = replace(self.tenant, allowed_modes=("rlm",))
        self.assertEqual(resolve_overflow_policy(
            101, self.deployment, restricted, RequestOverflowDirective(True, "hybrid")
        ).reject_code, "overflow_forbidden_for_tenant")
        for platform, tenant, requested in [(10, 20, 30), (20, 10, 30), (20, 30, 10)]:
            result = resolve_overflow_policy(
                101, replace(self.deployment, default_deadline_seconds=platform),
                replace(restricted, max_deadline_seconds=tenant, allow_moa_advisors=False),
                RequestOverflowDirective(True, "rlm", requested, True))
            self.assertTrue(result.admitted)
            self.assertEqual(result.effective_deadline_seconds, 10)
            self.assertFalse(result.allow_moa_advisors)
        self.assertFalse(resolve_overflow_policy(
            101, self.deployment, self.tenant, RequestOverflowDirective(allow_moa_advisors=False)
        ).allow_moa_advisors)


class ProtocolTests(unittest.TestCase):
    def test_api_metadata_is_consumed_without_mutating_shared_mapping(self):
        for extras in ({"response_format": {"type": "json_object"}}, {"system": "instructions"}):
            original = {"fusion": {"overflow_context": False, "overflow_mode": "auto",
                                   "overflow_deadline_seconds": 11, "moa_advisors": False},
                        "public": "keep"}
            body = {"metadata": original, **extras}
            directive = parse_request_directive({}, body)
            self.assertEqual(directive, RequestOverflowDirective(False, "auto", 11.0, False))
            self.assertEqual(body, {"metadata": {"public": "keep"}, **extras})
            self.assertIn("fusion", original)
            self.assertEqual(parse_request_directive({}, body), RequestOverflowDirective())

    def test_headers_override_matching_metadata(self):
        for mode in ("off", "auto", "mapreduce", "rlm", "hybrid"):
            body = {"metadata": {"fusion": {"overflow_context": mode == "off",
                                            "overflow_mode": "off", "overflow_deadline": 1,
                                            "moa_advisors": True}}}
            directive = parse_request_directive(
                {"x-Fusion-Overflow-Context": mode.upper(),
                 "X-FUSION-OVERFLOW-DEADLINE": "2.5"}, body)
            self.assertEqual(body, {})
            self.assertEqual(directive, RequestOverflowDirective(mode != "off", mode, 2.5, True))

    def test_bad_directives_never_opt_in_or_inject_a_deadline(self):
        for invalid in ("bad", "", -1, float("inf"), "nan", [], True):
            body = {"metadata": {"fusion": "invalid"}}
            directive = parse_request_directive(
                {"X-Fusion-Overflow-Deadline": invalid, "X-Fusion-Overflow-Context": "bad"},
                body)
            self.assertFalse(directive.requested_enabled)
            self.assertIsNone(directive.requested_deadline_seconds)
            self.assertEqual(body, {})

    def test_protocol_errors_and_safe_headers(self):
        code = "overflow_disabled"
        opening = build_openai_error_body(code)
        self.assertEqual(opening["error"]["type"], "invalid_request_error")
        self.assertEqual(opening["error"]["code"], "context_length_exceeded")
        anthropic = build_anthropic_error_body(code)
        self.assertEqual(anthropic["type"], "error")
        self.assertEqual(anthropic["error"]["type"], "invalid_request_error")
        for protocol in ("openai", "anthropic"):
            self.assertNotIn("raw-input", json.dumps(build_error_body(protocol, "raw-input")))
            self.assertIn("final_invalid", json.dumps(build_error_body(protocol, "final_invalid")))
        decision = resolve_overflow_policy(
            1_048_577, DeploymentOverflowConfig(enabled=True), TenantOverflowPolicy(),
            RequestOverflowDirective(True, "rlm"), "green", 0)
        self.assertEqual(build_response_headers(
            decision, "universal-rlm-fallback-mr", ["long_reader", "critic", "critic", "raw-input"]
        ), {"X-Fusion-Context-Path": "virtual", "X-Fusion-Pool-Tier": "green",
            "X-Fusion-Overflow-Strategy": "universal-rlm-fallback-mr",
            "X-Fusion-MoA-Roles": "long_reader,critic"})
        filtered = build_response_headers(replace(decision, pool_tier="raw-input"),
                                          "raw-input", ["raw-input"])
        self.assertEqual(filtered, {"X-Fusion-Context-Path": "virtual"})
