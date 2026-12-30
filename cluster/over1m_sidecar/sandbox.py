"""A bounded interpreter for calculations on one read-only workspace snapshot.

No Python bytecode is compiled from the input. In particular, names never
resolve to live Python functions, modules, or attributes. Only the fixed
dispatch tables below can call host functions.
"""
import ast
from collections import Counter
from dataclasses import fields
import json
import math
import operator
import os
import re
import resource
import selectors
import signal
import statistics
import subprocess
import sys
import time
from typing import Callable, Any


_OUTPUT = 16 * 1024
_INPUT = 64 * 1024 * 1024


def _snapshot(code, bundle, vctx, end):
    """One bounded JSON header followed by raw UTF-8, no temporary files.

    Materialize optional indices only when referenced. Code still has to pass
    the AST validator in the child and can never select an arbitrary attribute.
    """
    tables = {} if bundle is None else {**bundle.csv_files, **bundle.sheets}
    pages = {} if bundle is None else {
        str(k): page["text"] for k, page in bundle.pdf_pages.items()
    }
    text, segments, messages = "", [], []
    if vctx is not None:
        text, segments, messages = vctx.text, vctx.segments, vctx.messages
    if len(text) > _INPUT:
        raise ValueError("workspace too large")
    stats = dict(chars=len(text), lines=text.count("\n") + 1, segments=len(segments),
                 messages=len(messages), tables=len(tables), pages=len(pages))
    metadata = []
    if any(key in code for key in ("SEGMENTS", "get_segment", "get_outline")):
        if len(segments) > 100_000:
            raise ValueError("segment index too large")
        metadata = [{f.name: getattr(seg, f.name) for f in fields(seg)} for seg in segments]
    header = [code, tables, pages, metadata, messages if "MESSAGES" in code else [], stats]
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"))
    data = bytearray()
    for i, fragment in enumerate(encoder.iterencode(header)):
        # Cap object count as well as bytes. Tiny JSON containers can otherwise
        # expand into millions of Python objects during child deserialization.
        if i >= 2_000_000 or len(fragment) > _INPUT - len(data) or time.monotonic() >= end:
            raise ValueError("workspace or time limit exceeded")
        data.extend(fragment.encode())
        if len(data) >= _INPUT:
            raise ValueError("workspace too large")
    data.append(10)
    remaining = _INPUT - len(data)
    yield data
    del data
    for offset in range(0, len(text), 65536):
        chunk = text[offset:offset + 65536].encode()
        remaining -= len(chunk)
        if remaining < 0:
            raise ValueError("workspace too large")
        yield chunk


def _stream(proc, chunks, end):
    # The deadline includes encoding and pipe backpressure, even if the child
    # stalls before consuming the header. The child writes only after EOF.
    with selectors.DefaultSelector() as selector:
        os.set_blocking(proc.stdin.fileno(), False)
        selector.register(proc.stdin, selectors.EVENT_WRITE)
        for chunk in chunks:
            pending = memoryview(chunk)
            while pending:
                left = end - time.monotonic()
                if left <= 0 or not selector.select(left):
                    raise ValueError("workspace or time limit exceeded")
                try:
                    pending = pending[os.write(proc.stdin.fileno(), pending):]
                except BlockingIOError:
                    continue
    proc.stdin.close()
    proc.stdin = None
    return proc.communicate(timeout=end - time.monotonic())[0]


class SafePythonSandbox:
    def __init__(self, bundle=None, timeout=3, *, vctx=None):
        if vctx is None and hasattr(bundle, "segments") and hasattr(bundle, "messages"):
            vctx, bundle = bundle, None
        self.vctx = vctx
        self.bundle = bundle if bundle is not None else getattr(vctx, "bundle", None)
        self.timeout = min(3.0, max(0.0, timeout))

    def run(self, code):
        if not isinstance(code, str) or not code.strip() or len(code) > 8192:
            raise ValueError("expected a short calculation")
        end = time.monotonic() + self.timeout
        chunks = _snapshot(code, self.bundle, self.vctx, end)
        try:
            with subprocess.Popen(
                [sys.executable, "-I", "-B", "-S", os.path.abspath(__file__)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env={}, close_fds=True, cwd="/",
            ) as proc:
                try:
                    data = _stream(proc, chunks, end)
                finally:
                    if proc.poll() is None:
                        proc.kill()
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise ValueError("calculation timed out or unavailable") from exc
        if proc.returncode or not 0 < len(data) <= _OUTPUT:
            raise ValueError("unsupported calculation or resource limit exceeded")
        return data.decode()


_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
}
_COMPARE = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
    ast.Gt: operator.gt, ast.LtE: operator.le, ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
}
_SCALAR: dict[str, Callable] = {"abs": abs, "round": round, "int": int, "float": float, "bool": bool}
_AGGREGATE: dict[str, Callable] = {
    "sum": sum, "min": min, "max": max, "any": any, "all": all,
    "math.fsum": math.fsum, "statistics.mean": statistics.mean,
    "statistics.median": statistics.median, "statistics.fmean": statistics.fmean,
    "statistics.stdev": statistics.stdev, "statistics.pstdev": statistics.pstdev,
    "statistics.variance": statistics.variance, "statistics.pvariance": statistics.pvariance,
    "statistics.mode": statistics.mode,
}
_MATH: dict[str, Callable] = {
    "math." + name: getattr(math, name)
    for name in ("ceil", "floor", "sqrt", "log", "log10", "exp", "fabs", "isfinite")
}
_REGEX = {"re.search", "re.match", "re.fullmatch", "re.findall"}
_CONTAINERS = {"list": list, "tuple": tuple, "set": set, "dict": dict}
_HELPERS = {
    "search_rows": ("query", "sheet", "limit"),
    "get_outline": ("offset", "limit"),
    "get_segment": ("seg_id", "start", "length"),
    "read_slice": ("start", "end"),
    "read_lines": ("start_line", "end_line"),
    "search_context": ("pattern", "mode", "limit"),
    "context_stats": (),
    "field_summary": ("field", "percentiles"),
}
_CALLS = (set(_HELPERS) | set(_SCALAR) | set(_AGGREGATE) | set(_MATH) | _REGEX | set(_CONTAINERS)
          | {"CONTEXT.split", "CONTEXT.count", "Counter", "collections.Counter", "json.loads", "len", "str", "range", "map",
             "filter", "zip", "enumerate", "get_sheet", "get_page", "sorted"})
_ALLOWED = {
    ast.Module, ast.Assign, ast.Expr, ast.Name, ast.Load, ast.Store, ast.Constant,
    ast.Call, ast.keyword, ast.Attribute, ast.Subscript, ast.Slice, ast.Tuple, ast.List,
    ast.Dict, ast.Set, ast.DictComp, ast.ListComp, ast.GeneratorExp, ast.comprehension,
    ast.IfExp, ast.Compare, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd, ast.BinOp,
    ast.BoolOp, ast.And, ast.Or, *_BINARY, *_COMPARE,
}


def _call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return node.value.id + "." + node.attr
    raise ValueError()


def _validate(tree):
    for index, node in enumerate(ast.walk(tree)):
        if index >= 512 or type(node) not in _ALLOWED:
            raise ValueError()
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError()
        if isinstance(node, ast.Attribute) and _call_name(node) not in _CALLS:
            raise ValueError()
        if isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name not in _CALLS:
                raise ValueError()
            if any(kw.arg not in _HELPERS.get(name, ()) for kw in node.keywords):
                raise ValueError()
        if isinstance(node, ast.comprehension) and node.is_async:
            raise ValueError()
        if isinstance(node, ast.Assign) and (
                len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name)):
            raise ValueError()


def _render(value):
    # Check the expanded size before repr/str, even for deeply aliased lists.
    left = _OUTPUT

    def count(item):
        nonlocal left
        left -= 1
        if left < 0:
            raise ValueError()
        if isinstance(item, (list, tuple, set, dict)):
            for child in item:
                count(child)
                if isinstance(item, dict):
                    count(item[child])
        elif isinstance(item, str):
            left -= len(item)
        else:
            left -= len(str(item))
        if left < 0:
            raise ValueError()

    count(value)
    result = str(value)
    if len(result.encode()) > _OUTPUT:
        raise ValueError()
    return result


class _Calculation:
    def __init__(self, tables, pages, segments, messages, stats, text):
        self.tables, self.pages = tables, pages
        self.segments, self.stats, self.text = segments, stats, text
        self.index = {seg["seg_id"]: seg for seg in segments}
        self.line_values: list[str] | None = None
        self.env = dict(CONTEXT=text, SEGMENTS=segments, MESSAGES=messages,
                        tables=tables, pages=pages)
        self.steps = 1_500_000
        self.items = 300_000
        self.chars = 4_000_000

    def allocate(self, items=0, chars=0):
        self.items -= items
        self.chars -= chars
        if self.items < 0 or self.chars < 0:
            raise ValueError()

    def execute(self, code):
        tree = ast.parse(code, mode="exec")
        # Treat a final print(expr, ...) as an output expression only. No
        # host function, stream, keyword or other side effect is exposed.
        last = tree.body[-1] if tree.body else None
        if (isinstance(last, ast.Expr) and isinstance(last.value, ast.Call)
                and isinstance(last.value.func, ast.Name) and last.value.func.id == "print"
                and last.value.args and not last.value.keywords):
            args = last.value.args
            last.value = args[0] if len(args) == 1 else ast.Tuple(elts=args, ctx=ast.Load())
        _validate(tree)
        if any(isinstance(node, ast.Name) and node.id == "LINES" for node in ast.walk(tree)):
            self.env["LINES"] = self.context_lines()
        answer = None
        for stmt in tree.body:
            if not isinstance(stmt, (ast.Expr, ast.Assign)):
                raise ValueError()
            answer = self.expr(stmt.value)
            if isinstance(stmt, ast.Assign):
                if not isinstance(stmt.targets[0], ast.Name):
                    raise ValueError()
                self.env[stmt.targets[0].id] = answer
                answer = self.env.get("result")
        return _render(answer)

    def expr(self, node):
        self.steps -= 1
        if self.steps < 0:
            raise ValueError()
        value = self._eval_node(node)
        if isinstance(value, int) and value.bit_length() > 512:
            raise ValueError()
        return value

    def _eval_node(self, node):
        if isinstance(node, ast.Name):
            return self.env[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (
                int, float, str, bool, type(None)):
            return node.value
        if isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name in ("map", "filter"):
                fn, source = node.args
                scalar = _call_name(fn)
                if scalar not in _SCALAR and scalar != "str":
                    raise ValueError()
                seq = self.expr(source)
                self.allocate(len(seq))
                return list((map if name == "map" else filter)(
                    lambda x: self.call(scalar, [x]), seq))
            args = [self.expr(x) for x in node.args]
            if name in _HELPERS:
                kwargs = {kw.arg: self.expr(kw.value) for kw in node.keywords}
                return getattr(self, name)(*args, **kwargs)
            return self.call(name, args)
        if isinstance(node, ast.Subscript):
            seq = self.expr(node.value)
            key: Any = node.slice
            if isinstance(key, ast.Slice):
                key = slice(*(self.expr(x) if x else None for x in
                              (key.lower, key.upper, key.step)))
                length = len(range(*key.indices(len(seq))))
                if isinstance(seq, str):
                    self.allocate(chars=length)
                else:
                    self.allocate(length)
            else:
                key = self.expr(key)
            return seq[key]
        if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.DictComp)):
            return self.comprehension(node)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            self.allocate(len(node.elts) + 1)
            return {ast.List: list, ast.Tuple: tuple, ast.Set: set}[type(node)](
                self.expr(x) for x in node.elts)
        if isinstance(node, ast.Dict):
            self.allocate(len(node.keys) + 1)
            return {self.expr(k): self.expr(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.IfExp):
            return self.expr(node.body if self.expr(node.test) else node.orelse)
        if isinstance(node, ast.BoolOp):
            for child in node.values:
                value = self.expr(child)
                if bool(value) == isinstance(node.op, ast.Or):
                    break
            return value
        if isinstance(node, ast.Compare):
            lhs = self.expr(node.left)
            for op, rhs in zip(node.ops, node.comparators):
                value = self.expr(rhs)
                if not _COMPARE[type(op)](lhs, value):
                    return False
                lhs = value
            return True
        if isinstance(node, ast.UnaryOp):
            operand = self.expr(node.operand)
            if isinstance(node.op, ast.Not):
                return not operand
            return -operand if isinstance(node.op, ast.USub) else +operand
        if isinstance(node, ast.BinOp):
            a, b = self.expr(node.left), self.expr(node.right)
            if not all(type(x) in (int, float) for x in (a, b)):
                raise ValueError()
            return _BINARY[type(node.op)](a, b)
        raise ValueError()

    def comprehension(self, node):
        gen, = node.generators
        variables = [gen.target] if isinstance(gen.target, ast.Name) else gen.target.elts
        source = self.expr(gen.iter)
        outer = self.env
        self.env = outer.copy()
        result: Any = {} if isinstance(node, ast.DictComp) else []
        for element in source:
            values = [element] if isinstance(gen.target, ast.Name) else element
            if len(variables) != len(values):
                raise ValueError()
            for key, value in zip(variables, values):
                self.env[key.id] = value
            if all(self.expr(pred) for pred in gen.ifs):
                if isinstance(node, ast.DictComp):
                    self.allocate(2)
                    result[self.expr(node.key)] = self.expr(node.value)
                else:
                    self.allocate(1)
                    result.append(self.expr(node.elt))
        self.env = outer
        return result

    def context_lines(self):
        if self.line_values is None:
            self.allocate(self.stats["lines"])
            self.line_values = self.text.split("\n")
        return self.line_values

    def field_summary(self, field, percentiles=(50, 90, 95, 99)):
        """Aggregate whitespace-delimited key=value fields without exposing Python methods."""
        if not isinstance(field, str) or not re.fullmatch(r"[\w.-]{1,80}", field):
            raise ValueError()
        if (not isinstance(percentiles, (list, tuple)) or len(percentiles) > 12
                or any(type(p) not in (int, float) or not 0 < p <= 100 for p in percentiles)):
            raise ValueError()
        pattern = re.compile(r"(?<!\S)" + re.escape(field) + r"=(\S+)")
        counts: Counter[str] = Counter()
        numbers = []
        skipped = 0
        for match in pattern.finditer(self.text):
            # Check the span before copying a potentially multi-megabyte value.
            if match.end(1) - match.start(1) > 128:
                skipped += 1
                continue
            value = match[1]
            self.allocate(2, len(value))
            counts[value] += 1
            if re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", value):
                numbers.append(float(value) if "." in value else int(value))
        n = sum(counts.values())
        result = dict(field=field, count=n, distinct=len(counts), skipped_long_values=skipped)
        if len(counts) <= 64:
            result["counts"] = dict(counts)
        if n and len(numbers) == n:
            numbers.sort()
            result.update(mean=statistics.mean(numbers), minimum=numbers[0], maximum=numbers[-1])
            for p in percentiles:
                result[f"p{p}"] = numbers[math.ceil(p * n / 100) - 1]
        return result

    def context_stats(self):
        return self.stats

    def get_outline(self, offset=0, limit=50):
        if offset < 0 or not 1 <= limit <= 50:
            raise ValueError()
        rows = []
        for seg in self.segments[offset:offset + limit]:
            self.allocate(6)
            rows.append(dict(seg_id=seg["seg_id"], title=seg["title"][:48],
                             char_start=seg["char_start"], char_end=seg["char_end"],
                             line_start=seg["line_start"], line_end=seg["line_end"]))
        return rows

    def get_segment(self, seg_id, start=0, length=8000):
        seg = self.index[seg_id]
        if start < 0 or not 0 <= length <= 32768:
            raise ValueError()
        left = min(seg["char_start"] + start, seg["char_end"])
        return self.read_slice(left, min(left + length, seg["char_end"]))

    def read_slice(self, start, end):
        if not 0 <= start <= end or end - start > 32768:
            raise ValueError()
        self.allocate(chars=end - start)
        return self.text[start:end]

    def read_lines(self, start_line, end_line):
        if not 1 <= start_line <= end_line:
            raise ValueError()
        left, right = 0, len(self.text)
        for line, match in enumerate(re.finditer("\n", self.text), 1):
            self.steps -= 1
            if self.steps < 0:
                raise ValueError()
            if line == start_line - 1:
                left = match.end()
            if line == end_line:
                right = match.end()
                break
        if start_line > self.stats["lines"]:
            return ""
        return self.read_slice(left, right)

    def search_context(self, pattern, mode="literal", limit=20):
        if not pattern or not 1 <= limit <= 100 or mode not in ("literal", "regex"):
            raise ValueError()
        if len(pattern) > 256:
            raise ValueError()
        rx = re.compile(re.escape(pattern)) if mode == "literal" else _regex(pattern)
        hits = []
        for match in rx.finditer(self.text):
            self.allocate(4, 256)
            hits.append(dict(char_start=match.start(), char_end=match.end(),
                             excerpt=self.text[max(0, match.start() - 64):match.start() + 192]))
            if len(hits) == limit:
                break
        return hits

    def search_rows(self, query, sheet=None, limit=20):
        tables = self.tables.values() if sheet is None else [self.tables[sheet]]
        found = []
        needle = str(query).casefold() if isinstance(query, (str, int, float)) else None
        if not needle or len(needle) > 512 or not 1 <= limit <= 100:
            raise ValueError()
        for table in tables:
            for row in table["rows"]:
                self.steps -= 1
                if self.steps < 0:
                    raise ValueError()
                if needle in str(row).casefold():
                    self.allocate(1)
                    found.append(row)
                    if len(found) >= limit:
                        return found
        return found

    def charge_json(self, value):
        self.allocate(1)
        if isinstance(value, dict):
            self.allocate(len(value))
            for child in value.values():
                self.charge_json(child)
        elif isinstance(value, list):
            for child in value:
                self.charge_json(child)

    def call(self, name, args):
        if name == "CONTEXT.split" and args == ["\n"]:
            return self.context_lines()
        if name == "CONTEXT.count" and len(args) == 1 and isinstance(args[0], str) and 0 < len(args[0]) <= 256:
            return self.text.count(args[0])
        if name == "get_sheet":
            return self.tables[args[0]]
        if name == "get_page":
            return self.pages[_render(args[0])]
        if name == "len":
            return len(*args)
        if name in ("Counter", "collections.Counter"):
            seq, = args
            self.allocate(1 + 2 * len(seq))
            return dict(Counter(seq))
        if name == "json.loads":
            raw, = args
            if not isinstance(raw, str) or len(raw) > 32768:
                raise ValueError()
            self.allocate(chars=len(raw))
            value = json.loads(raw, parse_int=_small_int)
            self.charge_json(value)
            return value
        if name == "str":
            result = _render(args[0])
            self.allocate(chars=len(result))
            return result
        if name in _SCALAR or name in _MATH:
            if name == "round" and len(args) > 1 and not -512 <= args[1] <= 512:
                raise ValueError()
            if name in ("int", "float") and isinstance(args[0], str) and len(args[0]) > 128:
                raise ValueError()
            return (_SCALAR if name in _SCALAR else _MATH)[name](*args)
        if name in _AGGREGATE:
            if name in ("min", "max") and len(args) > 1:
                return _AGGREGATE[name](*args)
            seq, = args
            self.allocate(len(seq))
            if name == "sum" and any(type(x) not in (bool, int, float) for x in seq):
                raise ValueError()
            return _AGGREGATE[name](seq)
        if name == "range":
            seq = range(*args)
            self.allocate(len(seq))
            return list(seq)
        if name in _CONTAINERS or name == "sorted":
            self.allocate(1 + (len(args[0]) if args else 0))
            return (sorted if name == "sorted" else _CONTAINERS[name])(*args)
        if name in ("enumerate", "zip"):
            self.allocate((len(args) + 2) * len(args[0]))
            return list((zip if name == "zip" else enumerate)(*args))
        if name in _REGEX:
            pattern, text = args
            rx = _regex(pattern)
            if name == "re.findall":
                # Charge spans before copying any captures. Never materialize
                # an unbounded findall result on a multi-megabyte string.
                matches = []
                for match in rx.finditer(text):
                    self.allocate(1 + rx.groups, max(1, rx.groups) * (match.end() - match.start()))
                    if rx.groups > 1:
                        matches.append(match.groups(""))
                    else:
                        matches.append(match.group(rx.groups) or "")
                return matches
            return bool({"re.match": rx.match, "re.search": rx.search,
                         "re.fullmatch": rx.fullmatch}[name](text))
        raise ValueError()


def _small_int(value):
    if len(value) > 128:
        raise ValueError()
    return int(value)


def _regex(pattern):
    # No lookarounds, counted repeats or repeated capture groups. The subprocess
    # deadline is still required for other expensive backtracking patterns.
    if (len(pattern) > 256 or "(?" in pattern or "{" in pattern
            or pattern.count("(") > 8 or re.search(r"\)[+*?]", pattern)):
        raise ValueError()
    return re.compile(pattern)


def _restrict(event, args):
    if event.startswith(("open", "socket.", "subprocess.", "os.", "ctypes.", "import")):
        raise PermissionError()


def _check_rss(*_):
    # Darwin reports ru_maxrss in bytes. This is a cooperative backstop:
    # long-running C calls may delay Python signal delivery.
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 512 << 20:
        raise MemoryError()


def _worker():
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    elif sys.platform == "darwin":
        signal.signal(signal.SIGALRM, _check_rss)
        signal.setitimer(signal.ITIMER_REAL, 0.05, 0.05)
    for which, limit in ((resource.RLIMIT_CPU, 3), (resource.RLIMIT_CORE, 0),
                         (resource.RLIMIT_FSIZE, 0), (resource.RLIMIT_NOFILE, 3)):
        resource.setrlimit(which, (limit, limit))
    sys.addaudithook(_restrict)
    stream = sys.stdin.buffer
    header = stream.readline(_INPUT + 1)
    if not header.endswith(b"\n") or len(header) > _INPUT:
        raise ValueError()
    code, tables, pages, segments, messages, stats = json.loads(header)
    remaining = _INPUT - len(header)
    del header
    text = stream.read(remaining + 1).decode()
    if len(text) != stats["chars"]:
        raise ValueError()
    calc = _Calculation(tables, pages, segments, messages, stats, text)
    output = calc.execute(code).encode()
    if sys.platform == "darwin":
        _check_rss()
    sys.stdout.buffer.write(output)


if __name__ == "__main__":
    try:
        _worker()
    except Exception:
        sys.exit(1)
