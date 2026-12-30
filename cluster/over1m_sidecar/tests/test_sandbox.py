import time
import unittest
from types import SimpleNamespace

if not __package__:
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "over1m_sidecar.tests"

from ..sandbox import SafePythonSandbox


class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.bundle = SimpleNamespace(
            sheets={"Sales": {"headers": ["name", "value"], "row_count": 2,
                              "rows": [["east", "3"], ["west", "5"]]}},
            csv_files={"Costs": {"headers": ["value"], "row_count": 1, "rows": [["1"]]}},
            pdf_pages={"2": {"text": "Revenue 8", "image_url": {"url": "ignored"}}},
        )
        self.box = SafePythonSandbox(self.bundle)

    def test_calculation(self):
        code = """rows = get_sheet('Sales')['rows']
amounts = [int(r[1]) for r in rows if r[0]]
result = (statistics.mean(amounts), sum(amounts), math.sqrt(25))"""
        self.assertEqual(self.box.run(code), "(4, 8, 5.0)")
        self.assertEqual(self.box.run("sum(map(int, get_sheet('Costs')['rows'][0]))"), "1")
        self.assertEqual(self.box.run("sum(i*x for i,x in enumerate(range(3)))"), "5")

    def test_lookup(self):
        self.assertEqual(self.box.run("search_rows('EAST', sheet='Sales', limit=1)"),
                         "[['east', '3']]")
        self.assertEqual(self.box.run("re.findall('[0-9]+',get_page(2))"), "['8']")
        self.assertEqual(self.box.run("get_page(2)"), "Revenue 8")

    def test_no_host_access(self):
        for code in (
            "import os", "from math import sqrt", "__import__('sys')", "open('x')",
            "().__class__.__bases__[0].__subclasses__()", "get_page.__globals__",
            "get_sheet('Sales')['rows'][0] = 0", "get_sheet('Sales').clear()",
            "str.format('{0.__class__}', 1)", "eval('1')", "global a", "nonlocal a",
            "del a", "class A: pass", "async def f(): pass", "(lambda: 2)()",
            "[x async for x in []]", "1 if True else open('x')", "map(open, ['x'])",
            "math.__dict__", "re.compile('bad')", "getattr(str, 'format')",
        ):
            with self.subTest(code=code), self.assertRaises(ValueError):
                self.box.run(code)
        self.assertEqual(self.bundle.sheets["Sales"]["rows"][0], ["east", "3"])

    def test_no_unbounded_work(self):
        for code in (
            "while True: pass", "list(range(10**10))", "list(range(999999999))",
            "[0] * 999999999", "'a' * 999999999", "round(2, -999999999)",
            "[range(100000) for x in range(100000)]", "sum([[1],[2]])",
            "re.findall('(?=(.*))', 'abc')", "re.match('(a?){999999999}', 'a')",
            "a = [0]\n" + "a = [a,a]\n" * 32 + "str(a)",
        ):
            with self.subTest(code=code), self.assertRaises(ValueError):
                self.box.run(code)

    def test_deadline_kills_running_regex(self):
        start = time.monotonic()
        with self.assertRaises(ValueError):
            SafePythonSandbox(timeout=0.15).run("re.search('(a+)+$', '" + "a"*100 + "!')")
        self.assertLess(time.monotonic() - start, 3)
        self.assertEqual(SafePythonSandbox(timeout=10).timeout, 3)

    def test_output_bytes(self):
        for code in ("range(12000)", "'" + "字"*6000 + "'"):
            with self.subTest(chars=len(code)), self.assertRaises(ValueError):
                self.box.run(code)
