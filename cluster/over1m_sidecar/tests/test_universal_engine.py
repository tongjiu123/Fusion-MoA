"""Offline checks of the universal route. No credentials, models or remote I/O."""
import base64
import hashlib
import http.client
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "over1m_sidecar.tests"

from .. import bench_live
from ..classifier import estimate_messages, estimate_tokens, parts
from ..config import Config, Over1MRescueError
from ..sandbox import SafePythonSandbox
from ..server import Sidecar
from ..strategy_router import execute_universal, select_strategy
from ..universal_mapreduce import UniversalMapReduceExecutor, worker_messages
from ..universal_prepass import universal_prepass
from ..universal_rlm import UniversalRLMExecutor
from ..virtual_context import VirtualContext


def user(text):
    return {"role": "user", "content": text}


def request(text, task="Find the relevant entry."):
    return {"model": "test", "messages": [user(text), user(task)]}


def reply(text=None, tool=None, **arguments):
    message = {"role": "assistant", "content": text}
    if tool:
        message["tool_calls"] = [{"type": "function", "id": "action", "function": {
            "name": tool, "arguments": json.dumps(arguments)}}]
    return {"choices": [{"message": message}], "usage": {
        "prompt_tokens": 30, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 7}}}


CONTRACT = dict(tools=[{"type": "function", "function": {
    "name": "report", "parameters": {"type": "object"}}}],
    tool_choice="required", parallel_tool_calls=False, stop=["END"],
    response_format={"type": "json_schema", "json_schema": {
        "name": "answer", "schema": {"type": "object"}}},
    chat_template_kwargs={"enable_thinking": False})


class ProtocolTests(unittest.TestCase):
    def test_role_boundaries_and_multiplicity_in_the_workspace(self):
        block = "\n".join(["event"] * 400)
        messages = [user(block), {"role": "system", "content": block}, user(block)]
        compact, stats = universal_prepass(messages)
        self.assertEqual(compact[:2], messages[:2])
        self.assertEqual(stats["duplicate_blocks"], 1)
        body = request(block + "\n\n" + block, "Count the events.")
        self.assertEqual(universal_prepass(body["messages"])[1]["duplicate_blocks"], 1)

        def llm(messages, **opts):
            if not opts.get("tools"):
                self.assertIn("800", messages[-1]["content"])
                return reply("800")
            if messages[-1]["role"] == "tool":
                self.assertEqual(messages[-1]["content"], "800")
                return reply("Count verified.")
            return reply(tool="run_python_readonly", code="len(re.findall('event', CONTEXT))")

        result, _ = execute_universal(body, Config(enable_specialized_plugins=False),
                                      llm, time.monotonic() + 10, mode="rlm")
        self.assertEqual(result["usage"]["total_tokens"], 3 * 32)

    def test_duplicate_references_and_native_reentry(self):
        paragraph = "观测" * 1024
        body = request("\n\n".join([paragraph] * 520))
        self.assertGreater(estimate_messages(body["messages"]), 1_048_576)
        compact, stats = universal_prepass(body["messages"])
        self.assertEqual(select_strategy(VirtualContext(body["messages"]), body), "universal_prepass_native")
        self.assertEqual(stats["duplicate_blocks"], 519)
        text = compact[0]["content"]
        digest = hashlib.sha256(paragraph.encode()).hexdigest()
        self.assertEqual(text.count(f"[DUPLICATE_BLOCK_REF sha256={digest} first_seen=msg#"), 519)
        self.assertEqual(text.count(paragraph), 1)
        short = [user(paragraph[:-1])] * 2
        self.assertEqual(universal_prepass(short)[0], short)
        llm = Mock(return_value=reply("ok"))
        result, strategy = execute_universal(body, Config(enable_specialized_plugins=False),
                                             llm, time.monotonic() + 10)
        self.assertEqual(strategy, "universal_prepass_native")
        self.assertEqual(result["choices"][0]["message"]["content"], "ok")
        llm.assert_called_once()
        self.assertEqual(llm.call_args.args[0], compact)
        self.assertEqual(body["messages"][0]["content"].count(paragraph), 520)

    def test_embedded_image_and_overflow(self):
        encoded = base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(100)).decode()
        uri = "data:image/png;base64," + encoded
        embedded = json.dumps({"type": "image", "source": {
            "type": "base64", "media_type": "image/png", "data": encoded}})
        messages = [user("before " + uri), {"role": "tool", "tool_call_id": "a",
                                            "content": embedded + " after"}]
        compact, stats = universal_prepass(messages, image_cap=1)
        blocks = [p for m in compact for p in parts(m["content"])]
        self.assertEqual([p["image_url"]["url"] for p in blocks if p["type"] == "image_url"], [uri])
        self.assertEqual((stats["images"], stats["omitted_images"]), (1, 1))
        self.assertEqual(compact[1]["tool_call_id"], "a")
        text = "".join(p["text"] for p in blocks if p["type"] == "text")
        for word in ("before", "after", "sha256="):
            self.assertIn(word, text)
        self.assertNotIn(encoded, text)

    def test_route_profile_and_override(self):
        for task, expected in (("Summarize all chapters and compare their conclusions.", "mapreduce"),
                               ("Trace the root cause across files.", "rlm"),
                               ("Count occurrences and compute p95 latency.", "rlm"),
                               ("Find the shipment identifier.", "rlm")):
            with self.subTest(task=task):
                body = request("0123456789" * 1600, task)
                ctx = VirtualContext(body["messages"])
                self.assertEqual(select_strategy(ctx, body, target_max_tokens=8000),
                                 "universal_" + expected)
                for mode in ("mapreduce", "rlm"):
                    self.assertEqual(select_strategy(ctx, body, mode), "universal_" + mode)
        body = request("合" * 3_700_000, "Summarize all chapters.")
        self.assertEqual(select_strategy(VirtualContext(body["messages"]), body), "universal_rlm")

    def test_hybrid_uses_both_sources_and_preserves_images(self):
        encoded = base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(16)).decode()
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}
        body = request([{"type": "text", "text": "source"}, image])

        def llm(messages, **opts):
            content = messages[-1]["content"]
            if isinstance(content, list):
                self.assertEqual(content[-1], image)
                self.assertIn("mapped observation", content[0]["text"])
                self.assertIn("calculation", content[0]["text"])
                return reply("combined")
            if opts.get("tools"):
                self.assertIn("mapped observation", content)
                return reply("calculation")
            self.assertIn("[SHARD_METADATA", content)
            return reply("mapped observation")

        result, strategy = execute_universal(body, Config(enable_specialized_plugins=False),
                                             llm, time.monotonic() + 10, mode="hybrid")
        self.assertEqual(strategy, "universal_hybrid")
        self.assertEqual(result["usage"]["total_tokens"], 3 * 32)

    def test_final_rejects_internal_tools_and_invalid_json(self):
        cfg = Config(enable_specialized_plugins=False)
        for bad in (reply(tool="read_slice", seg_id="private"), reply("{bad"), reply('{"x":NaN}')):
            with self.assertRaises(Over1MRescueError):
                body = dict(request("source"), **CONTRACT)
                body["tool_choice"] = "auto"
                execute_universal(body, cfg, Mock(return_value=bad), time.monotonic() + 2)
        with self.assertRaises(Over1MRescueError):
            execute_universal(dict(request("source"), **CONTRACT), cfg,
                              Mock(return_value=reply("{}")), time.monotonic() + 2)

    def test_plugin_switch_and_fallback(self):
        self.assertFalse(Config.from_env({"OVER1M_UNIVERSAL_MODE": "1"}).enable_specialized_plugins)
        with self.assertRaises(ValueError):
            Config.from_env({"OVER1M_ENABLE_PLUGINS": "false"})
        cfg = Config.from_env({"OVER1M_ENABLE_PLUGINS": "1"})
        self.assertTrue(cfg.universal_mode and cfg.enable_specialized_plugins)
        server = Sidecar(cfg, Mock(return_value=reply("OK")), port=0)
        self.addCleanup(server.server_close)
        headers: list[tuple] = []
        server.run(json.dumps(request("plain evidence")), False, "auto", 1200000,
                   time.monotonic() + 5, headers.append)
        self.assertEqual(headers[0][2]["Strategy"], "universal-prepass-native")

    def test_http_modes_and_no_empty_success(self):
        config = Config.from_env({"OVER1M_ENABLE_PLUGINS": "0"})
        self.assertFalse(config.enable_specialized_plugins)
        mock = Mock(return_value=reply("ok"))
        server = Sidecar(config, mock, port=0)
        threading.Thread(target=server.serve_forever, args=(.01,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def post(mode):
            conn = http.client.HTTPConnection('localhost', server.server_port, timeout=5)
            try:
                conn.request("POST", "/v1/chat/completions", json.dumps(request("source")), {
                    "X-Fusion-Over1M-Mode": mode, "X-Fusion-Over1M-Orig-Tokens-Est": "1200000"})
                result = conn.getresponse()
                return result.status, result.getheader("X-Fusion-Over1M-Strategy"), json.loads(result.read())
            finally:
                conn.close()

        with patch.object(sys.modules[Sidecar.__module__], "classify_request",
                          side_effect=AssertionError("plugin path was used")):
            for mode, strategy in (("auto", "universal-prepass-native"), ("rlm", "universal-rlm"),
                                   ("mapreduce", "universal-mapreduce")):
                status, header, payload = post(mode)
                self.assertEqual((status, header), (200, strategy))
                self.assertEqual(payload["choices"][0]["message"]["content"], "ok")
            for mode in ("legacy", "invalid"):
                self.assertEqual(post(mode)[0], 400)
            mock.return_value = reply(" ")
            self.assertEqual(post("auto")[0], 400)


class GuardTests(unittest.TestCase):
    def test_no_inference_when_busy_unknown_or_missing_key(self):
        suite = Mock()
        with patch.object(bench_live, "_active", side_effect=[1, TimeoutError(), 0]):
            for key in (object(), object(), None):
                status, rows = bench_live.guarded_suite(suite, "localhost", key)
                self.assertTrue(status.startswith("skipped"))
                self.assertFalse(rows)
        suite.assert_not_called()

    def test_external_activity_aborts_and_prevents_new_posts(self):
        def harness(guard):
            sock = Mock()
            guard.sockets[sock] = time.monotonic() + 30
            self.assertTrue(guard.stop.wait(3))
            with self.assertRaises(ValueError):
                guard.check()
            self.closed = sock
            return []

        with patch.object(bench_live, "_active", side_effect=[0, 2]):
            status, _ = bench_live.guarded_suite(harness, "localhost", object())
        self.assertTrue(status.startswith("aborted"))
        self.closed.shutdown.assert_called()


class IndexTests(unittest.TestCase):
    def test_structural_index_and_coordinates(self):
        content = ("# Opening\nNotes\ndiff --git a/data.py b/data.py\n"
                   "def normalize(value):\n    return value\n"
                   "2026-02-01T12:00:00Z key=791\n## Summary\n实验室监控")
        body = request(content)
        body["messages"].insert(0, {"role": "system", "content": "Use citations."})
        ctx = VirtualContext(body["messages"])
        self.assertEqual(ctx.text, content)
        self.assertEqual(ctx.instructions, body["messages"][:1])
        self.assertEqual(ctx.question, body["messages"][-1]["content"])
        self.assertGreaterEqual(len(ctx.segments), 4)
        self.assertEqual(len({s.seg_id for s in ctx.segments}), len(ctx.segments))
        self.assertEqual("".join(ctx.text[s.char_start:s.char_end] for s in ctx.segments), content)
        for s in ctx.segments:
            raw = content[s.char_start:s.char_end]
            self.assertEqual(s.content_sha256, hashlib.sha256(raw.encode()).hexdigest())
            self.assertEqual(s.line_start, 1 + content.count("\n", 0, s.char_start))
            self.assertEqual(ctx.read_segment(s.seg_id, 0, len(raw)), raw)
        for query, mode, expected in (("normalize", "bm25", "normalize"), ("实验室", "bm25", "实验室"),
                                      ("key=791", "literal", "key=791"), ("key=\\d+", "regex", "key=791")):
            with self.subTest(query=query):
                hit = ctx.search(query, mode=mode, top_k=1)[0]
                self.assertIn(expected, hit["excerpt"])
                self.assertIn(expected, ctx.read_lines(hit["line_start"], hit["line_end"]))
                self.assertTrue(ctx.search(query, mode=mode, seg_prefix=hit["seg_id"]))
                if mode != "bm25":
                    self.assertEqual(content[hit["char_start"]:hit["char_end"]], expected)

    def test_regex_guard_and_byte_caps(self):
        ctx = VirtualContext([user("a" * 100_000 + "!\n" + "字" * 50_000), user("Question?")])
        begin = time.monotonic()
        for pattern in ("(a+)+$", "x" * 257, "["):
            with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                ctx.search(pattern, mode="regex")
        self.assertLess(time.monotonic() - begin, 4)
        for text in (ctx.read_lines(2, 2), ctx.read_slice(100002, len(ctx.text)),
                     ctx.read_segment(ctx.segments[-2].seg_id, limit=100_000)):
            self.assertTrue(text)
            self.assertLessEqual(len(text.encode()), 32768)

    def test_stable_shards_and_followup(self):
        doc = "x" * 50_000 + "\n" + "日志行\n" * 10_000
        messages = [user(doc), user("First question?")]
        first = VirtualContext(messages)
        follow = VirtualContext(messages + [{"role": "assistant", "content": "Answer"}, user("What else?")])
        shards = first.build_shards(6000, 500)
        other = follow.build_shards(6000, 500)
        self.assertGreater(len(shards), 2)
        self.assertEqual(shards[0].char_range[0], 0)
        self.assertEqual(shards[-1].char_range[1], len(doc))
        self.assertEqual([s.content_sha256 for s in shards], [s.content_sha256 for s in other])
        end = 0
        for s, t in zip(shards, other):
            a, b = s.char_range
            if end:
                self.assertLess(a, end)
                self.assertGreaterEqual(estimate_tokens(doc[a:end]), 495)
            self.assertGreater(b, end)
            end = b
            self.assertEqual(s.text, doc[a:b])
            self.assertLessEqual(estimate_tokens(s.text), 6000)
            self.assertEqual(s.sticky_prefix, t.sticky_prefix)
            before, after = worker_messages(s, first), worker_messages(t, follow)
            self.assertEqual(before[0], after[0])
            self.assertEqual(before[1]["content"].split("[CURRENT_TASK]")[0],
                             after[1]["content"].split("[CURRENT_TASK]")[0])
            self.assertIn("What else?", after[1]["content"])


class MapTests(unittest.TestCase):
    def test_boundary_order_filter_and_final_contract(self):
        doc = ("x" * 79 + "\n") * 160
        body = request(doc, "Compare all labels.")
        boundary = VirtualContext(body["messages"]).build_shards(500, 100)[0].char_range[1]
        doc = doc[:boundary - 6] + "ALPHA\nBRAVO" + doc[boundary + 5:]
        body = dict(request(doc, "Compare all labels."), **CONTRACT)
        ctx = VirtualContext(body["messages"])
        seen = []
        shards = ctx.build_shards(500, 100)
        self.assertFalse("BRAVO" in shards[0].text)
        self.assertIn("ALPHA\nBRAVO", shards[1].text)

        def llm(messages, **opts):
            content = messages[-1]["content"]
            if content.startswith("[WORKSPACE_EVIDENCE]"):
                self.assertEqual({key: opts[key] for key in CONTRACT}, CONTRACT)
                self.assertIn(shards[1].shard_id, content)
                self.assertIn("found both", content)
                self.assertNotIn("NO_EVIDENCE", content)
                return reply(tool="report", success=True)
            self.assertFalse({"tools", "tool_choice", "response_format", "stop", "parallel_tool_calls"} & opts.keys())
            self.assertTrue(content.startswith("[SHARD_METADATA shard_sha256="))
            self.assertTrue(content.endswith("[CURRENT_TASK]\n" + ctx.question))
            seen.append(messages)
            return reply("found both" if "ALPHA\nBRAVO" in content else "NO_EVIDENCE")

        executor = UniversalMapReduceExecutor(llm, shard_tokens=500, overlap_tokens=100)
        response = executor.run(ctx, body, time.monotonic() + 10)
        self.assertEqual(response["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "report")
        self.assertEqual(len(seen), len(shards))
        self.assertEqual(len({messages[0]["content"] for messages in seen}), 1)
        self.assertEqual(response["usage"]["prompt_tokens_details"]["cached_tokens"], 7 * (1 + len(shards)))

    def test_recursive_reduce_and_bounded_verification(self):
        body = dict(request("SOURCE" + "9" * 48000), **CONTRACT)
        body["tool_choice"] = "auto"  # This case expects a JSON answer, no external tool invocation.
        ctx = VirtualContext(body["messages"])
        second_wave, confirms = [], []

        def llm(messages, **opts):
            self.assertLess(estimate_messages(messages), 8192)
            system, content = messages[0]["content"], messages[-1]["content"]
            if content.startswith("[WORKSPACE_EVIDENCE]"):
                self.assertIn("confirmed", content)
                self.assertEqual(opts["response_format"], CONTRACT["response_format"])
                return reply('{"answer":true}')
            self.assertFalse({"tools", "tool_choice", "response_format", "stop"} & opts.keys())
            if system.startswith("Reduce the evidence"):
                if "digest-record" in content:
                    second_wave.append(True)
                return reply("digest-record " + "1" * 800 + " VERIFY_SLICE: 0..6")
            if system.startswith("Verify the evidence"):
                self.assertIn("\nSOURCE\n", content)
                confirms.append(content)
                return reply("confirmed VERIFY_SLICE: 0..6")
            return reply("4" * 1800)

        executor = UniversalMapReduceExecutor(llm, target_max_tokens=8192,
                                              shard_tokens=3000, overlap_tokens=120)
        executor.run(ctx, body, time.monotonic() + 10)
        self.assertTrue(second_wave)
        self.assertEqual(len(confirms), 1)


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.body = dict(request('{"count":17}\nstatus=42\nstatus=42'), **CONTRACT)
        self.ctx = VirtualContext(self.body["messages"])
        self.deadline = time.monotonic() + 10

    def test_outline_search_slice_and_calculation(self):
        executor = UniversalRLMExecutor(None)

        def tool(name, **args):
            result, usage = executor.execute(self.ctx, name, args, self.deadline)
            self.assertFalse(usage)
            return result

        segment = json.loads(tool("get_outline", limit=1))[0]["seg_id"]
        self.assertIn("count", tool("read_slice", seg_id=segment))
        hit = json.loads(tool("search_context", query="status=42", mode="literal"))[0]
        self.assertEqual(tool("read_slice", char_start=hit["char_start"], char_end=hit["char_end"]), "status=42")
        self.assertEqual(tool("read_slice", start_line=2, end_line=2).strip(), "status=42")
        code = """n = json.loads(LINES[0])['count']
vals = [int(x) for x in re.findall('status=([0-9]+)', CONTEXT)]
s = SEGMENTS[0]['seg_id']
(n, Counter(vals)[42], statistics.mean(vals), MESSAGES[0]['role'],
 get_outline()[0]['seg_id'] == s, get_segment(s, 0, 1) == read_slice(0, 1),
 re.search('count', read_lines(1, 1)), context_stats()['chars'] == len(CONTEXT),
 len(search_context('status')))"""
        self.assertEqual(tool("run_python_readonly", code=code),
                         "(17, 2, 42, 'user', True, True, True, True, 2)")

    def test_sandbox_escape_and_large_readonly_input(self):
        box = SafePythonSandbox(vctx=self.ctx)
        for code in ("LINES[0] = 'changed'", "get_segment.__globals__", "CONTEXT.__class__",
                     "json.loads.__call__('1')", "MESSAGES.clear()", "open('/dev/null')"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                box.run(code)
        ctx = VirtualContext([user("a" * 25_000_000 + "END"), user("Which suffix?")])
        box = SafePythonSandbox(vctx=ctx)
        self.assertEqual(box.run("len(CONTEXT), CONTEXT[-3:]"), "(25000003, 'END')")
        with self.assertRaises(ValueError):
            box.run("CONTEXT[:17000]")

    def test_parallel_subreaders_and_synthesis(self):
        tasks = [{"char_start": 0, "char_end": 12, "question": "Which quantity?"},
                 {"seg_id": self.ctx.segments[0].seg_id, "question": "Which status?"}]
        readers = threading.Barrier(2, timeout=3)
        tools = {"get_outline", "search_context", "read_slice", "run_python_readonly", "sub_llm_batch"}

        def llm(messages, **opts):
            content = messages[-1]["content"]
            if content.startswith("[WORKSPACE_EVIDENCE]"):
                self.assertIn("evidence captured", content)
                self.assertEqual({key: opts[key] for key in CONTRACT}, CONTRACT)
                return reply(tool="report", count=17)
            if content.startswith("[SUB_CONTEXT "):
                self.assertFalse({"tools", "tool_choice", "response_format", "stop"} & opts.keys())
                self.assertLess(content.index('"count"'), content.index("[CURRENT_TASK]"))
                readers.wait()
                return reply("17" if content.endswith("quantity?") else "42")
            self.assertNotIn("response_format", opts)
            self.assertEqual({t["function"]["name"] for t in opts["tools"]}, tools)
            if messages[-1]["role"] == "tool":
                results = json.loads(content)
                self.assertEqual([r["answer"] for r in results], ["17", "42"])
                self.assertEqual(results[0]["char_end"], 12)
                return reply("evidence captured")
            return reply(tool="sub_llm_batch", tasks=tasks)

        result = UniversalRLMExecutor(llm).run(self.ctx, self.body, self.deadline)
        self.assertEqual(result["usage"]["total_tokens"], 5 * 32)
        self.assertEqual(result["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "report")

    def test_subreader_guards(self):
        task = {"char_start": 0, "char_end": 12, "question": "Which quantity?"}
        mock = Mock(return_value=reply(tool="sub_llm_batch", tasks=[task]))
        for executor, tasks, deadline in (
                (UniversalRLMExecutor(mock, max_fanout=1), [task, task], self.deadline),
                (UniversalRLMExecutor(mock, max_sub_tokens=10), [task], self.deadline),
                (UniversalRLMExecutor(mock), [task], 0)):
            with self.assertRaises(Over1MRescueError):
                executor.execute(self.ctx, "sub_llm_batch", {"tasks": tasks}, deadline, self.body)
        mock.assert_not_called()
        with self.assertRaises(Over1MRescueError):
            UniversalRLMExecutor(mock).run(self.ctx, self.body, self.deadline)
        self.assertEqual(mock.call_count, 2)  # Planner then one reader, no grandchildren.

        def repeat(messages, **opts):
            return reply(tool="sub_llm_batch", tasks=[task]) if opts.get("tools") else reply("17")

        mock = Mock(side_effect=repeat)
        with self.assertRaises(Over1MRescueError):
            UniversalRLMExecutor(mock, max_sub_tokens=1800).run(self.ctx, self.body, self.deadline)
        self.assertEqual(mock.call_count, 3)  # Second batch exceeds cumulative budget.


if __name__ == "__main__":
    unittest.main()
