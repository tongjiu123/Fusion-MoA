"""Offline routing, transport and executor tests."""
from concurrent.futures import ThreadPoolExecutor
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "over1m_sidecar.tests"

from ..classifier import PATTERNS, classify_request, estimate_tokens
from ..config import Config, Over1MRescueError
from ..protocol import openai_request
from ..server import Sidecar
from ..tier1_lossless import (clean_s5_code_review, compact_s4_multi_table, parse_s1,
                             repair_s3_b64_in_tool, split_s1_json_batch, stitch_s1_json_responses)
from ..tier2_moa_rlm import (ArtifactIndexCache, ArtifactParser, ModalityMoAExecutor,
                            RLMWorkspaceLoop, unpack)


def user(content):
    return [{"role": "user", "content": content}]


def batch():
    items = [{"id": i, "prompt": f"<TASK_PROMPT>{i%2}</TASK_PROMPT>"
              "<CONTESTANT_RESPONSE>same</CONTESTANT_RESPONSE>"} for i in (3, 2, 1)]
    return "Judge each item in the JSON array independently\n" + json.dumps(items)


def text(value):
    return {"type": "text", "text": value}


def image(n):
    return {"type": "image_url", "image_url": {"url": "local-image-" + str(n)}}


def response(value, calls=None):
    msg = {"role": "assistant", "content": value}
    if calls:
        msg["tool_calls"] = calls
    return {"choices": [{"message": msg}], "usage": {
        "prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11,
        "prompt_tokens_details": {"cached_tokens": 2}}}


class RoutingTests(unittest.TestCase):
    def test_env(self):
        config = Config.from_env({"OVER1M_RESCUE_TIERS": "T1,T2,T3",
                                  "OVER1M_MAX_CONCURRENT": "3", "OVER1M_KEEPALIVE_SECONDS": ".5"})
        self.assertEqual(config.rescue_tiers, ("T1", "T2", "T3"))
        self.assertEqual((config.max_concurrent, config.keepalive_seconds), (3, .5))
        self.assertEqual(Config.from_env({}), Config())
        for field, value in (("MAX_FANOUT", "7"), ("RESCUE_TIERS", "T3"), ("DEADLINE_SECONDS", "nan")):
            with self.assertRaises(ValueError):
                Config.from_env({"OVER1M_" + field: value})

    def test_structures(self):
        self.assertEqual(len(PATTERNS), 9)
        for marker, subtype in PATTERNS.items():
            with self.subTest(subtype=subtype):
                body = {"messages": user([text(marker), image(1)])}
                self.assertEqual(classify_request(body), subtype)
                self.assertEqual(classify_request(body, 100), "T0_native_fit")
        self.assertEqual(classify_request({"messages": user("q") * 10}), "S8_true_multiturn_agent_loop")
        self.assertEqual(classify_request({"messages": user("doc")}), "S9_other_deliverable_or_doc")
        self.assertTrue(classify_request({"messages": [{"role": "tool", "content":
                                                        "data:image/png;base64,YQ=="}]}).startswith("S3"))

    def test_estimator(self):
        self.assertEqual(estimate_tokens("0" * 10 + "表" * 10 + "x" * 32, 2), 2030)


class LosslessTests(unittest.TestCase):
    def test_batch_round_trip(self):
        prefix, original = parse_s1(batch())
        batches, ids = split_s1_json_batch(batch())
        self.assertEqual(len(batches), 2)
        self.assertTrue(all(b.startswith(prefix) for b in batches))
        self.assertEqual(parse_s1(batches[0])[1], [original[0], original[2]])
        self.assertEqual(parse_s1(batches[1])[1], [original[1]])
        replies = ['```json\n[{"id":2}]\n```', '[{"id":1},{"id":3}]']
        self.assertEqual([i["id"] for i in json.loads(stitch_s1_json_responses(replies, ids))], ids)
        smaller, _ = split_s1_json_batch(batch(), 64)
        self.assertEqual(len(smaller), 3)
        self.assertTrue(all(estimate_tokens(b) <= 64 for b in smaller))

    def test_reject_invalid_batches(self):
        for reply in ('[]', '{}', 'bad', '[{"id":1}]', '[{"id":1},{"id":1}]',
                      '[{"id":1},{"id":3}]', '[{"id":1},{"id":"2"}]', '[{"id":1,"id":2}]'):
            with self.subTest(reply=reply), self.assertRaises(Over1MRescueError) as err:
                stitch_s1_json_responses([reply], [1, 2])
            self.assertEqual(err.exception.status, 400)
        with self.assertRaises(Over1MRescueError):
            split_s1_json_batch(batch(), 1)

    def test_recent_images(self):
        raw = json.dumps({"type": "image", "source": {
            "type": "base64", "data": "YQ==", "media_type": "image/png"}})
        messages = user("q") + [{"role": "tool", "tool_call_id": str(i),
                                "content": "before" + raw + "after"} for i in range(9)]
        messages[-1]["content"] = [text("data:image/png;base64,Yg==")]
        result = repair_s3_b64_in_tool(messages)
        self.assertEqual([m.get("tool_call_id") for m in result], [m.get("tool_call_id") for m in messages])
        self.assertEqual(result[0], messages[0])
        self.assertIn("bytes=1, sha256=", result[1]["content"][1]["text"])
        self.assertEqual(sum(p["type"] == "image_url" for m in result[1:] for p in m["content"]), 8)
        self.assertEqual(result[2]["content"][0], text("before"))
        self.assertEqual(result[2]["content"][-1], text("after"))
        self.assertEqual(result[-1]["content"][0]["image_url"]["url"], "data:image/png;base64,Yg==")
        for uri in ("", "!", "ab"):
            with self.assertRaises(Over1MRescueError):
                repair_s3_b64_in_tool([{"role": "tool", "content": "data:image/png;base64," + uri}])

    def test_tables(self):
        record = dict(table_caption="caption", table_chapter="chapter", issue_date=2023,
                      table_footnote="footnote", table_columns=["alpha", "beta"],
                      table_rows=json.dumps([["one", "two"], ["three", "four"]]),
                      table_content="<table>duplicate</table>")
        for data in ({"2015": [record]}, [record]):
            payload = {"tables": data, "row_name": "unit"}
            result = compact_s4_multi_table("Keep\n**Tables**\n" + json.dumps(payload) + "\n**Next**")
            for token in ("Keep", "unit", "caption", "chapter", "2023", "footnote", "alpha", "beta",
                          "one\ttwo\nthree\tfour", "**Next**"):
                self.assertIn(token, result)
            self.assertNotIn("duplicate", result)

    def test_html_and_projected_cells(self):
        html = "<table><tr><th>head</th></tr><tr><td>A&amp;B</td><td>42</td></tr></table>"
        for extra in ({}, dict(table_rows=[["A&B"]], table_row_columns=[0])):
            result = compact_s4_multi_table("**Tables**\n" + json.dumps([dict(table_content=html, **extra)]))
            self.assertIn("A&B\t42", result)

    def test_source(self):
        files = ["a.mkv", "b.woff2", "vendor/a.js", "dist/ui.js", "refs/a.txt",
                 "node_modules/a.ts", "build/out", "x.min.css", "package-lock.json"]
        prompt = "criteria\n" + "".join("## " + f + "\nBAD\n" for f in files)
        prompt += "## blob\n" + "x"*31_000 + "\n## corrupt\n" + "\x01"*200
        prompt += "\n## code.ts\nlet icon='data:image/png;base64,YQ==';\nreturn 10;\n## Scoring\nwhole"
        result = clean_s5_code_review(prompt)
        self.assertEqual(result.count("[omitted non-source file:"), len(files) + 2)
        for value in ("criteria", "let icon=", "return 10;", "## Scoring\nwhole"):
            self.assertIn(value, result)
        for value in ("BAD", "YQ==", "\x01", "x"*30):
            self.assertNotIn(value, result)


def document(n=2):
    parts = [text("<rubric_item>revenue 2024</rubric_item>"),
             text('{"version":"xlsx-exact-formulas-v1","formula_pool":{"@F1":"=A2+1"}}\n'
                  "Sheet Main; state=visible\nA1=Year | B1=Revenue\nA2=2024 | B2='@F1'\n"
                  "=== Sheet: Other ===\nYear\tAmount\n2024\t10\n"
                  '### export.csv\ncountry,amount\n"AB,CD",42\n')]
    for i in range(1, n+1):
        parts.extend([text(f"PDF page {i}/{n}\nRevenue 2024 page {i}"), image(i)])
    return user(parts)


class WorkspaceTests(unittest.TestCase):
    def test_formats(self):
        messages = document()
        bundle = ArtifactParser().parse(messages)
        self.assertEqual(bundle.rubric_items, ["revenue 2024"])
        self.assertEqual(bundle.sheets["Main"]["rows"][1], ["2024", "=A2+1"])
        self.assertEqual(bundle.sheets["Other"]["rows"][1], ["2024", "10"])
        self.assertEqual(bundle.csv_files["export.csv"]["rows"], [["AB,CD", "42"]])
        self.assertIs(bundle.pdf_pages["2"]["image_url"], messages[0]["content"][-1])
        self.assertIn("Main", bundle.toc())
        self.assertGreater(bundle.rank("2024", scope="sheet")[0]["score"], 0)
        formulas = {"version": "xlsx-exact-formulas-v1", "sheets": {"Test": {"A1": "=3"}}}
        self.assertIn("Test", ArtifactParser().parse(user(json.dumps(formulas))).sheets)

    def test_exact_cache_and_isolation(self):
        cache = ArtifactIndexCache()
        first = cache.get_or_parse(document())
        other = document()
        other[0]["content"][0] = text("<rubric_item>new</rubric_item>")
        second = cache.get_or_parse(other)
        self.assertEqual(first.sha256, second.sha256)
        self.assertEqual(second.rubric_items, ["new"])
        self.assertIs(first.sheets, second.sheets)
        other[0]["content"][-1] = image(400)
        third = cache.get_or_parse(other)
        self.assertNotEqual(first.sha256, third.sha256)
        self.assertEqual(third.pdf_pages["2"]["image_url"], image(400))
        self.assertEqual((cache.hits, cache.misses), (1, 2))

    def test_lru_ttl(self):
        cache = ArtifactIndexCache(2, 5)
        with patch("time.monotonic", return_value=10):
            for key in "abacb":
                cache.get_or_parse(user(key))
        self.assertEqual((cache.hits, cache.misses), (1, 4))
        with patch("time.monotonic", return_value=16):
            cache.get_or_parse(user("b"))
        self.assertEqual(cache.misses, 5)

    def test_parallel_synthesis(self):
        barrier = threading.Barrier(3)
        def mock(messages, **kwargs):
            if len(messages) == 2:
                barrier.wait(3)
                return response("NO_EVIDENCE")
            parts = messages[0]["content"]
            self.assertEqual(sum(p["type"] == "image_url" for p in parts), 16)
            self.assertNotIn("NO_EVIDENCE", parts[0]["text"])
            self.assertIn("12345", parts[0]["text"])
            return response("final")
        answer, usage = ModalityMoAExecutor(mock, 3).run(ArtifactParser().parse(document(22)),
                                                         calculation="12340+5")
        self.assertEqual(answer, "final")
        self.assertEqual(usage["total_tokens"], 44)
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 8)

    def test_tools_and_turns(self):
        calls = [("list_artifacts", {}), ("search_text", {"pattern": "revenue"}),
                 ("run_python_readonly", {"code": "sum([20,22])"}),
                 ("view_page_images", {"page_ids": list(range(1, 31))})]
        def mock(messages, **kwargs):
            self.assertEqual(len(kwargs["tools"]), 4)
            if len(messages) == 2:
                return response(None, [{"type": "function", "id": str(i), "function":
                                       {"name": name, "arguments": json.dumps(args)}}
                                       for i, (name, args) in enumerate(calls)])
            self.assertEqual([m["tool_call_id"] for m in messages if m["role"] == "tool"],
                             ["0", "1", "2", "3"])
            self.assertEqual(messages[5]["content"], "42")
            self.assertEqual(sum(p["type"] == "image_url" for p in messages[-1]["content"]), 16)
            return response("verified")
        answer, usage = RLMWorkspaceLoop(mock).run(ArtifactParser().parse(document(30)))
        self.assertEqual((answer, usage["total_tokens"]), ("verified", 22))

    def test_limits_and_malformed_tools(self):
        bundle = ArtifactParser().parse(document())
        turns = []
        def forever(messages, **kwargs):
            turns.append(1)
            return response(None, [{"type": "function", "id": "a", "function": {
                "name": "list_artifacts", "arguments": "{}"}}])
        with self.assertRaises(Over1MRescueError):
            RLMWorkspaceLoop(forever, 12).run(bundle)
        self.assertEqual(len(turns), 5)
        with self.assertRaises(Over1MRescueError):
            RLMWorkspaceLoop(forever).run(bundle, deadline=0)
        with self.assertRaises(Over1MRescueError):
            unpack(response(None, [{}]), True)


class MockUpstream(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions" or data["stream"]:
            self.send_error(400)
            return
        _, items = parse_s1(data["messages"][0]["content"])
        time.sleep(.06)
        payload = json.dumps(response(json.dumps([{"id": item["id"]} for item in reversed(items)]))).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class HttpTests(unittest.TestCase):
    def start(self, server):
        thread = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_port

    def request(self, port, prompt=None, stream=False, path="/v1/chat/completions",
                proven=1100000, mode=""):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
        try:
            if prompt is None:
                conn.request("GET", path)
            else:
                body = dict(model="model", messages=user(prompt), stream=stream)
                conn.request("POST", path, json.dumps(body), {
                    "X-Fusion-Over1M-Orig-Tokens-Est": str(proven), "X-Fusion-Over1M-Mode": mode})
            res = conn.getresponse()
            return res.status, res.headers, res.read().decode()
        finally:
            conn.close()

    def test_local_upstream_sse_and_headers(self):
        peer = self.start(ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream))
        port = self.start(Sidecar(Config(upstream_base_url=f"http://127.0.0.1:{peer}/v1",
                                         keepalive_seconds=.01), port=0))
        self.assertEqual(self.request(port, path="/health")[0], 200)
        status, headers, body = self.request(port, batch())
        self.assertEqual(status, 200)
        for name, expected in (("Tier", "T1"), ("Subtype", "S1_json_batch_judge"),
                               ("Strategy", "batch-judge"), ("Workers", "2"), ("Orig-Tokens-Est", "1100000")):
            self.assertEqual(headers["X-Fusion-Over1M-" + name], expected)
        result = json.loads(body)
        self.assertEqual(result["usage"]["total_tokens"], 22)
        self.assertEqual(json.loads(result["choices"][0]["message"]["content"]),
                         [{"id": 3}, {"id": 2}, {"id": 1}])
        status, headers, sse = self.request(port, batch(), True)
        self.assertEqual(status, 200)
        self.assertNotIn(": keepalive\n\n", sse)
        self.assertIn('"total_tokens":22', sse)
        self.assertTrue(sse.endswith("data: [DONE]\n\n"))
        self.assertEqual(json.loads(self.request(port, path="/stats")[2])["completed"], 2)

    def test_no_empty_success_and_disabled(self):
        port = self.start(Sidecar(Config(), lambda *a, **k: response(" "), 0))
        for prompt in (batch(), "unknown doc", "Judge each item in the JSON array independently"):
            status, _, data = self.request(port, prompt, True)
            self.assertEqual(status, 400)
            self.assertTrue(json.loads(data)["error"]["message"])

    def test_late_error(self):
        def invalid(*a, **k):
            time.sleep(.07)
            return response("[]")
        port = self.start(Sidecar(Config(keepalive_seconds=.01), invalid, 0))
        status, _, body = self.request(port, batch(), True)
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(body))
        self.assertNotIn("[DONE]", body)

    def test_deadline_and_shedding(self):
        entered = threading.Event()
        release = threading.Event()
        def stalled(*a, **k):
            entered.set()
            release.wait(2)
            return response("unused")
        port = self.start(Sidecar(Config(max_concurrent=1, deadline_seconds=.25), stalled, 0))
        with ThreadPoolExecutor(1) as pool:
            start = time.monotonic()
            task = pool.submit(self.request, port, batch())
            try:
                self.assertTrue(entered.wait(1))
                self.assertEqual(self.request(port, batch())[0], 429)
                self.assertEqual(task.result(timeout=1)[0], 400)
                self.assertLess(time.monotonic() - start, 1)
            finally:
                release.set()

    def test_trickling_upstream_releases_slot(self):
        class Trickle(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                try:
                    self.wfile.write(b"HTTP/1.0 200 OK\r\nContent-Length: 100\r\n\r\n")
                    for _ in range(100):
                        self.wfile.write(b" ")
                        time.sleep(.04)
                except OSError:
                    pass
        peer = self.start(ThreadingHTTPServer(("127.0.0.1", 0), Trickle))
        config = Config(upstream_base_url=f"http://127.0.0.1:{peer}", deadline_seconds=.2)
        port = self.start(Sidecar(config, port=0))
        status, _, _ = self.request(port, "small", proven=10)
        self.assertEqual(status, 400)
        until = time.monotonic() + .5
        while time.monotonic() < until:
            active = json.loads(self.request(port, path="/stats")[2])["active"]
            if not active:
                break
            time.sleep(.01)
        self.assertEqual(active, 0)

    def test_anthropic_and_native(self):
        port = self.start(Sidecar(Config(), lambda *a, **k: response("hello"), 0))
        code, headers, body = self.request(port, [text("q")], False, "/v1/messages", 100)
        self.assertEqual(code, 200)
        self.assertEqual(headers["X-Fusion-Over1M-Tier"], "T0")
        self.assertEqual(json.loads(body)["usage"]["input_tokens"], 9)
        sse = self.request(port, "q", True, "/v1/messages", 100)[2]
        self.assertIn("event: message_stop", sse)
        translated = openai_request({"messages": user([{"type": "tool_result", "tool_use_id": "call1",
                                                        "content": "result"}]), "tool_choice": {"type": "any"}})
        self.assertEqual(translated["messages"][0]["tool_call_id"], "call1")
        self.assertEqual(translated["tool_choice"], "required")

    def test_tier2_policy(self):
        config = Config(rescue_tiers=("T1", "T2"), max_fanout=2)
        port = self.start(Sidecar(config, lambda *a, **k: response("ok"), 0))
        code, h, data = self.request(port, document()[0]["content"])
        self.assertEqual((code, h["X-Fusion-Over1M-Tier"]), (200, "T2"))
        self.assertEqual(json.loads(data)["usage"]["total_tokens"], 33)
        code, h, data = self.request(port, document()[0]["content"], mode="rlm")
        self.assertEqual((code, h["X-Fusion-Over1M-Strategy"]), (200, "rlm"))
        self.assertEqual(json.loads(data)["usage"]["total_tokens"], 22)


if __name__ == "__main__":
    unittest.main()
