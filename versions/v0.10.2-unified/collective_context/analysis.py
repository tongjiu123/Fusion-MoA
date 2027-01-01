"""Offline, descriptive M2-C1 analysis of Route-A trial attempts (v0.10.1.1).

Reads only files an attempt already wrote (``result.json`` / ``assignment.json``,
the private ``service/expert-io.jsonl`` capture, ``service/control/*`` request and
response bodies and controller receipts, ``service/gateway.jsonl``,
``service/observations.jsonl``, the trial's ``model-profile.json`` /
``registration.json`` and, in run_matrix layouts, the job's ``protocol.json`` /
``job.json`` / ``interrupted.json`` and the run root's ``schedule.json``). It never
calls a model, never contacts the network and never changes a run directory.

Everything here is **descriptive**:

* The expert-to-D12 "linkage" is a *lexical* overlap between tokens suggested in
  an expert output and tokens in D12's next K native tool calls, with the window
  cut at the next consult's request. Its main label is relative to D12's own
  trajectory (``novel_to_trajectory`` only when an overlapping token was in
  neither D12's request history at the consult nor its Memo); generic utilities
  and lone options never decide a label. Overlap is not adoption.
* Packet-relative novelty and ``expert_used_given_ref`` depend on the size of the
  view's packet by construction; they are reported per view only and never
  pooled across views.
* ``first_modify`` is a heuristic (an analysis-own strict write classifier).
* The matrix is block aware: (task, repeat) blocks, intent-to-treat by the
  assigned condition, complete required blocks only for the primary paired
  table, Agent seconds censored at the task limit on timeout, fill repeats and
  infrastructure-excluded attempts reported separately. No field supports a
  causal claim.

Missing inputs stay ``null`` (never zero). Outputs quote paths/commands from
task-private captures, so an analysis file is itself task-private (written 0600).

CLI::

    python -m collective_context.analysis attempt <attempt_dir> [--k 3] [--output a.json]
    python -m collective_context.analysis matrix <run_root> [<run_root> ...] [--k 3]
        [--label NAME] [--allow-mixed] [--output out.json] [--markdown out.md]
    python -m collective_context.analysis reconstruct <attempt_dir> [--request N ...]
        [--budgets budgets.json] [--output r.json]
"""

from __future__ import annotations

import argparse
from collections import Counter
import errno
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import stat as stat_module
import statistics
import sys
from typing import Any, Iterable, Iterator, Mapping, Sequence

# Public collective_context API only (ledger/view internals may change independently).
from . import CANDIDATE_ACTORS, VIEW_MODES, build_expert_views, build_ledger, content_text, normalize_budgets

ATTEMPT_SCHEMA = "fusion.v01011.m2c1_attempt_analysis.v2"
MATRIX_SCHEMA = "fusion.v01011.m2c1_matrix_analysis.v2"
RECONSTRUCT_SCHEMA = "fusion.v01011.m2c1_view_reconstruction.v1"
EXPERT_IO_SCHEMA = "fusion.v01011.expert_io.v1"
TRACE_SCHEMA = "fusion-moa-v0944-trace-v1"
DEFAULT_K = 3
WRITE_CLASSIFIER_VERSION = "analysis_strict_write.v1"
NO_OP_MARKERS = ("NO_CHANGE", "NO_ALTERNATIVE", "STATE_OK")
LINKAGE_LABELS = ("no_op", "no_overlap", "generic_overlap_only", "overlap_in_trajectory",
                  "novel_to_trajectory")
PACKET_RELATIVE_LABELS = ("in_packet", "novel_to_packet")
EXPERT_STATUSES = ("ok", "timeout", "truncated", "error", "empty")
TOKEN_KINDS = ("path", "command", "identifier", "option", "url")
ACTION_NAMES = frozenset({"NO_COLLABORATION", "D16_ONLY", "D9_ONLY", "D16_D9"})
MODEL_ACTORS = ("D12", "D16", "D9", "D13")
INFRA_ACTORS = ("D12", "D16", "D9")
# Transport-level failures (not the 120 s expert budget: ReadTimeout/TimeoutError are excluded).
TRANSPORT_ERRORS = frozenset({
    "ConnectError", "ConnectTimeout", "ReadError", "WriteError", "WriteTimeout", "PoolTimeout",
    "RemoteProtocolError", "LocalProtocolError", "ProtocolError", "NetworkError", "ProxyError",
    "TransportError", "UnsupportedProtocol", "ConnectionError", "ConnectionRefusedError",
    "ConnectionResetError", "BrokenPipeError", "ServerDisconnectedError", "ClientConnectorError"})
METHOD_NOTE = (
    "Descriptive lexical/observational analysis; no causal effect is claimed. Linkage compares tokens "
    "(commands, paths, identifiers, long options, URLs) in an expert output with D12's next K native "
    "tool calls after that consult, cut at the next consult's request; overlap is not adoption. "
    "The main label is relative to D12's own trajectory: novel_to_trajectory = a decisive overlapping "
    "token that was in neither D12's request history at the consult nor its Memo; "
    "overlap_in_trajectory = every decisive overlapping token was already there; generic utilities "
    "and lone options never decide a label (generic_overlap_only). Packet-relative novelty and "
    "expert_used_given_ref depend on the view's packet size by construction and are reported per view "
    "only, never pooled across views. first_modify is a heuristic: the first executed "
    "Write/Edit/MultiEdit/NotebookEdit call or shell-level write (redirection, file utilities, git "
    "write subcommands, package installs) after removing quoted strings and heredoc bodies; writes "
    "inside interpreter code, SQL, scripts or builds are not detected and are counted as unclassified. "
    "Missing values are null, never zero.")
BLOCK_NOTE = (
    "Unit = (task, repeat) block; intent-to-treat by assigned condition. The primary table uses complete "
    "required blocks only (every expected condition has a final, scored attempt that is not excluded as "
    "infrastructure_error/infrastructure_suspect); incomplete blocks are listed with the reason, never "
    "imputed. Fill repeats are never pooled with required repeats. Agent timeouts are censored at the "
    "task limit (never treated as the limit value): medians that fall on a censored value are reported "
    "as >= limit and restricted means are lower bounds. Raw Agent seconds are summarized per task limit "
    "and never averaged across different limits; pass counts and limit fractions pool tasks with "
    "different limits, as stated. Sign tests are descriptive (underpowered); no detectable difference "
    "does not mean no effect.")

# ---------------------------------------------------------------------------
# Lexical token extraction (deterministic heuristics; labelled as such)
# ---------------------------------------------------------------------------

_EXTENSIONS = frozenset(
    "py pyi pyx pxd js mjs cjs jsx ts tsx json jsonl yml yaml toml cfg ini conf env md rst "
    "txt csv tsv sql db sqlite sqlite3 sh bash zsh c h cc cpp cxx hpp hh rs go java kt kts "
    "scala rb php html htm css scss vim lua pl pm r jl swift m mm cs fs xml lock mod sum "
    "gradle ipynb log patch diff tex bib proto tf hcl gz tgz bz2 xz zip tar whl so dll o a out "
    "bin pem key crt cert pkl npy npz pt pth onnx gguf parquet arrow ml mli exe class jar "
    "wasm svg png jpg jpeg gif pdf mp3 mp4 wav service socket timer rules".split())
_BARE_FILES = frozenset({"Makefile", "makefile", "GNUmakefile", "Dockerfile", "Gemfile",
                         "Rakefile", "Procfile", "Pipfile", "Vagrantfile", "Jenkinsfile",
                         "Containerfile", "Justfile", "justfile"})
_GENERIC_PATHS = frozenset({"/", ".", "..", "~", "/tmp", "/dev/null", "/dev/stdout", "/dev/stderr",
                            "/app", "/root", "/home", "/usr", "/bin", "/etc", "/var", "/opt",
                            "/logs", "/workspace", "/repo", "/src", "/proc", "/sys", "/usr/bin",
                            "/usr/local", "/usr/local/bin", "/bin/bash", "/bin/sh", "/usr/bin/env"})
_SUBCOMMAND_TOOLS = frozenset({
    "git", "pip", "npm", "yarn", "pnpm", "cargo", "go", "docker", "kubectl", "apt", "apt-get",
    "brew", "conda", "uv", "poetry", "systemctl", "service", "make", "dotnet", "gem", "bundle",
    "rustup", "nix", "helm", "gh", "opam", "dune", "stack", "cabal", "mvn", "gradle", "composer",
    "npx", "pipx", "rails", "terraform", "redis-cli", "supervisorctl", "pg_ctl"})
_KNOWN_COMMANDS = _SUBCOMMAND_TOOLS | frozenset({
    "python", "pytest", "sed", "awk", "gawk", "grep", "egrep", "rg", "ag", "find", "fd", "perl",
    "ruby", "node", "deno", "bun", "curl", "wget", "tar", "unzip", "zip", "gzip", "gunzip",
    "chmod", "chown", "chgrp", "mv", "cp", "rm", "rmdir", "mkdir", "touch", "ln", "diff", "cmp",
    "patch", "sqlite3", "psql", "mysql", "mongo", "mongosh", "jq", "yq", "tee", "uniq", "cut",
    "tr", "xargs", "ssh", "scp", "rsync", "openssl", "gcc", "g++", "cc", "clang", "clang++",
    "cmake", "ninja", "meson", "javac", "java", "rustc", "ocaml", "ocamlfind", "ghc", "Rscript",
    "julia", "file", "stat", "du", "df", "ps", "kill", "pkill", "killall", "lsof", "netstat",
    "ss", "ip", "ping", "nc", "mount", "umount", "dd", "strings", "objdump", "readelf", "nm",
    "ldd", "strace", "ltrace", "gdb", "valgrind", "hexdump", "xxd", "od", "base64", "md5sum",
    "sha1sum", "sha256sum", "gpg", "crontab", "nginx", "pg_dump", "pg_restore", "tox", "black",
    "ruff", "mypy", "flake8", "pylint", "isort", "eslint", "prettier", "tsc", "webpack", "vite",
    "jest", "mocha", "vitest", "unittest", "nosetests", "coverage", "uvicorn", "gunicorn",
    "flask", "django-admin", "alembic", "ansible", "ansible-playbook", "vagrant", "qemu-img",
    "patchelf", "install", "update-alternatives", "dpkg", "rpm", "yum", "dnf", "apk", "pacman",
    "useradd", "usermod", "groupadd", "passwd", "su", "chroot", "iptables", "ufw", "journalctl",
    "timedatectl", "locale", "localedef", "env", "printenv", "uname", "nproc", "free", "top",
    "htop", "lscpu", "lsblk", "blkid", "fdisk", "mkfs", "losetup", "truncate", "split", "csplit",
    "comm", "join", "paste", "column", "fmt", "fold", "nl", "rev", "shuf", "seq", "yes", "bc",
    "dc", "expr", "date", "cal", "basename", "dirname", "realpath", "readlink", "mktemp", "tree",
    "zcat", "bzip2", "xz", "7z", "unrar", "convert", "ffmpeg", "sox", "pandoc", "latex",
    "pdflatex", "xelatex", "bibtex", "cython", "f2py", "nvcc", "nvidia-smi", "conda", "mamba",
    "micromamba", "virtualenv", "pyenv", "rbenv", "nvm", "asdf", "gofmt", "rustfmt", "clippy",
    "cargo-clippy", "shellcheck", "hadolint"})
_COMMAND_STOP = frozenset({
    "cd", "ls", "cat", "echo", "printf", "pwd", "head", "tail", "true", "false", "bash", "sh",
    "zsh", "export", "set", "unset", "source", "sleep", "clear", "exit", "which", "test", "read",
    "wc", "sort", "less", "more", "for", "in", "return", "local", "declare", "fi", "done", "esac",
    "case", "function", "alias", "type", "wait", "trap", "shift", "eval"})
_COMMAND_PREFIX = frozenset({"sudo", "time", "nohup", "env", "exec", "command", "builtin", "xargs",
                             "nice", "stdbuf", "then", "else", "elif", "do", "if", "while", "until",
                             "!", "{", "unbuffer"})
# Ubiquitous utilities: a lexical overlap on one of these alone never decides a linkage label.
_GENERIC_COMMANDS = frozenset({
    "grep", "egrep", "fgrep", "rg", "ag", "sed", "awk", "gawk", "find", "fd", "xargs", "tee", "cut",
    "tr", "uniq", "sort", "diff", "cmp", "file", "stat", "du", "df", "ps", "kill", "cp", "mv", "rm",
    "mkdir", "touch", "chmod", "ln", "tar", "gzip", "gunzip", "curl", "wget", "python", "python -c",
    "perl", "node", "env", "printenv", "jq", "base64", "xxd", "od", "hexdump", "strings", "md5sum",
    "sha1sum", "sha256sum", "date", "basename", "dirname", "realpath", "readlink", "column", "paste",
    "nl", "seq", "uname", "git", "pip", "make", "tree", "comm", "join", "expr", "timeout"})
_IDENT_STOP = frozenset({"NO_CHANGE", "NO_ALTERNATIVE", "STATE_OK", "NEXT_STEP", "NEXT_ACTION",
                         "VERIFIED_STATE", "IMPLEMENTATION_DELTA"})
_PROPOSED_MARKER = "[Read-only proposed tool calls; none executed]"
_BASH_TOOLS = frozenset({"bash", "shell", "terminal", "execute_command", "run_command"})

_SPLIT = re.compile(r"[\s'\"`()\[\]{}<>,;|&\\]+")
_TRAIL = ".,:;!?*"
_URL = re.compile(r"^[a-z][a-z0-9+.-]*://\S+$", re.I)
_OPTION = re.compile(r"^--[A-Za-z][\w-]*$")
_REF = re.compile(r"^(?:tool|user)(?::|@)[\w.@:-]+$")
_SEGMENT = re.compile(r"^[\w.@+*~-]+$")
_EXT_SPLIT = re.compile(r"^(.+)\.([A-Za-z][A-Za-z0-9]{0,7})$")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_CAMEL = re.compile(r"[a-z][A-Z]|[A-Z]{2,}[a-z]")
_LINE_SUFFIX = re.compile(r":\d+(?::\d+)?$")
_ASSIGN = re.compile(r"^[A-Za-z_]\w*=")
_DURATION = re.compile(r"^\d+(?:\.\d+)?[smhd]?$")
_CMD_WORD = re.compile(r"^[A-Za-z][A-Za-z0-9._+-]*$")
_SUBCMD = re.compile(r"^[a-z][\w-]*$")
_MODULE = re.compile(r"^[A-Za-z_][\w.]*$")
_CMD_SPLIT = re.compile(r"\n|;|&&|\|\||\||\$\(|`|\(|\)")
_FENCE = re.compile(r"```([^\n`]*)\n(.*?)(?:```|\Z)", re.S)
_INLINE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")
_DOLLAR_LINE = re.compile(r"(?m)^\s*\$\s+(.+)$")
_LABEL_LINE = re.compile(
    r"(?im)^[\s>*#-]*(?:NEXT STEP|NEXT ACTION|IMPLEMENTATION DELTA|CORRECTION|CHANGE|ROUTE|"
    r"ALTERNATIVE)\s*\**\s*[:：]\s*\**\s*(.+)$")
_LEAD_VERB = re.compile(r"^(?:(?:first|then|now)\s*,?\s+)?(?:run|execute|use|try|call|invoke)\s*[:,]?\s+",
                        re.I)
_PROSE_COMPOUND = re.compile(
    r"(?<![\w/.-])(git|pip3?|npm|yarn|pnpm|cargo|docker|kubectl|apt-get|apt|uv|conda|poetry|"
    r"systemctl|make|opam|dune|gem|bundle|brew|helm|gh)\s+(?:-{1,2}[\w=.-]+\s+){0,3}([a-z][\w-]+)")
_PROSE_PY_MODULE = re.compile(r"(?<![\w/.-])python[\d.]*\s+-m\s+([A-Za-z_][\w.]*)")


def _empty_tokens() -> dict[str, set[str]]:
    return {kind: set() for kind in (*TOKEN_KINDS, "ref")}


def _has_extension(name: str) -> bool:
    match = _EXT_SPLIT.match(name)
    if not match or match.group(2).lower() not in _EXTENSIONS:
        return False
    stem = match.group(1)
    return any(ch.isalpha() for ch in stem)


def path_token(chunk: str) -> str | None:
    """Return a normalized path-like token or None (generic roots are dropped)."""
    token = chunk
    explicit = token.startswith(("/", "~/", "./", "../"))
    while token.startswith("./"):
        token = token[2:]
    if len(token) > 1:
        token = token.rstrip("/")
    if not token:
        return None
    if "/" in token:
        segments = [s for s in token.split("/") if s and s != "."]
        if not segments or not all(_SEGMENT.match(s) for s in segments):
            return None
        if all(s.replace(".", "").isdigit() for s in segments):
            return None  # fractions, dates, version triples
        if not any(any(ch.isalpha() for ch in s) for s in segments):
            return None
        if not (_has_extension(segments[-1]) or len(segments) >= 3
                or (explicit and len(segments) >= 2)):
            return None
        return None if token in _GENERIC_PATHS else token
    if _has_extension(token) or token in _BARE_FILES:
        return token
    return None


def _identifier_token(chunk: str) -> str | None:
    if len(chunk) < 4 or not _IDENT.match(chunk):
        return None
    if not ("_" in chunk or "." in chunk or _CAMEL.search(chunk)):
        return None
    if chunk in _IDENT_STOP or chunk.upper() in _IDENT_STOP:
        return None
    return chunk


def _classify_chunk(raw: str, out: dict[str, set[str]], depth: int = 0) -> None:
    chunk = raw.strip(_TRAIL)
    if not chunk or len(chunk) > 240 or depth > 3:
        return
    if _URL.match(chunk):
        out["url"].add(chunk.rstrip("/"))
        return
    if chunk.startswith("--"):
        name = chunk.split("=", 1)[0]
        if _OPTION.match(name) and len(name) >= 4:
            out["option"].add(name)
        if "=" in chunk:
            _classify_chunk(chunk.split("=", 1)[1], out, depth + 1)
        return
    if chunk.startswith("-"):
        return
    if _REF.match(chunk):
        out["ref"].add(chunk)
        return
    if "=" in chunk:
        for part in chunk.split("="):
            if part:
                _classify_chunk(part, out, depth + 1)
        return
    chunk = _LINE_SUFFIX.sub("", chunk)
    if ":" in chunk:
        for part in chunk.split(":"):
            if part:
                _classify_chunk(part, out, depth + 1)
        return
    found = path_token(chunk)
    if found:
        out["path"].add(found)
        return
    ident = _identifier_token(chunk)
    if ident:
        out["identifier"].add(ident)


def text_tokens(text: str | None, out: dict[str, set[str]] | None = None) -> dict[str, set[str]]:
    """Paths, identifiers, long options, URLs and evidence-ref mentions in free text."""
    out = out if out is not None else _empty_tokens()
    if text:
        for raw in _SPLIT.split(text):
            _classify_chunk(raw, out)
    return out


def _normalize_command(word: str) -> str:
    word = word.rsplit("/", 1)[-1]
    if re.match(r"^python[\d.]*$", word):
        return "python"
    if re.match(r"^pip[\d.]*$", word):
        return "pip"
    return word


def _compound(head: str, rest: Sequence[str]) -> str:
    if head == "python":
        for j, word in enumerate(rest):
            if word == "-m" and j + 1 < len(rest) and _MODULE.match(rest[j + 1]):
                return f"python -m {rest[j + 1]}"
            if word == "-c":
                return "python -c"
            if not word.startswith("-"):
                break
        return "python"
    if head in _SUBCOMMAND_TOOLS:
        j = 0
        while j < len(rest):
            word = rest[j]
            if word.startswith("-"):
                j += 2 if (head == "git" and word in ("-C", "-c")) else 1
                continue
            if _SUBCMD.match(word):
                return f"{head} {word}"
            break
    return head


def command_tokens(text: str | None, *, known_only: bool = False) -> set[str]:
    """Command words (``sed``) or command+subcommand (``git gc``, ``python -m pytest``).

    ``known_only`` restricts heads to a fixed vocabulary; it is used for expert
    prose/code spans, where an arbitrary backticked word is not necessarily a command.
    """
    tokens: set[str] = set()
    for segment in _CMD_SPLIT.split(text or ""):
        words = [w.strip("'\"") for w in segment.split()]
        words = [w for w in words if w]
        i = 0
        while i < len(words):
            word = words[i]
            if _ASSIGN.match(word):
                i += 1
            elif word in _COMMAND_PREFIX:
                i += 1
                while i < len(words) and words[i].startswith("-"):
                    i += 1
            elif word == "timeout":
                i += 1
                while i < len(words) and (words[i].startswith("-") or _DURATION.match(words[i])):
                    i += 1
            else:
                break
        if i >= len(words):
            continue
        head = _normalize_command(words[i])
        if (not head or not _CMD_WORD.match(head) or _has_extension(head)
                or head in _COMMAND_STOP or head in _COMMAND_PREFIX):
            continue
        if known_only and head not in _KNOWN_COMMANDS:
            continue
        tokens.add(_compound(head, words[i + 1:]))
    return tokens


def prose_command_tokens(text: str | None) -> set[str]:
    tokens = set()
    for match in _PROSE_COMPOUND.finditer(text or ""):
        tokens.add(f"{_normalize_command(match.group(1))} {match.group(2)}")
    for match in _PROSE_PY_MODULE.finditer(text or ""):
        tokens.add(f"python -m {match.group(1)}")
    return tokens


def walk_strings(value: Any, key: str | None = None, depth: int = 0) -> Iterator[tuple[str | None, str]]:
    """Yield (key, string) for every string in a JSON value; JSON-in-string is expanded."""
    if depth > 16:
        return
    if isinstance(value, str):
        stripped = value.strip()
        if stripped[:1] in ("{", "[") and len(stripped) < 4_000_000:
            try:
                parsed = json.loads(stripped)
            except ValueError:
                parsed = None
            if isinstance(parsed, (dict, list)):
                yield from walk_strings(parsed, key, depth + 1)
                return
        yield key, value
    elif isinstance(value, Mapping):
        for name, item in value.items():
            yield None, str(name)
            yield from walk_strings(item, str(name), depth + 1)
    elif isinstance(value, list):
        for item in value:
            yield from walk_strings(item, key, depth + 1)


def _parse_arguments(call: Mapping[str, Any] | None) -> tuple[str | None, Any]:
    if not isinstance(call, Mapping):
        return None, None
    function = call.get("function") if isinstance(call.get("function"), Mapping) else {}
    name = function.get("name") if isinstance(function.get("name"), str) else None
    raw = function.get("arguments")
    if isinstance(raw, str):
        try:
            return name, json.loads(raw)
        except ValueError:
            return name, raw
    return name, raw


def call_tokens(call: Mapping[str, Any] | None) -> dict[str, set[str]]:
    """Tokens of one native tool call's name-independent arguments."""
    out = _empty_tokens()
    name, args = _parse_arguments(call)
    bash_like = (name or "").lower() in _BASH_TOOLS
    for key, text in walk_strings(args):
        if key is None and isinstance(args, Mapping):
            continue  # argument names are schema, not suggested content
        text_tokens(text, out)
        if key in ("command", "cmd") or (bash_like and key is None):
            out["command"] |= command_tokens(text)
    return out


def _proposed_calls(output: str) -> tuple[str, list[Mapping[str, Any]]]:
    if _PROPOSED_MARKER not in output:
        return output, []
    text, _, tail = output.rpartition(_PROPOSED_MARKER)
    try:
        calls = json.loads(tail.strip())
    except ValueError:
        return output, []
    return text, [c for c in calls if isinstance(c, Mapping)] if isinstance(calls, list) else []


def expert_tokens(output: str | None) -> dict[str, set[str]]:
    """Tokens an expert output suggests: free text + code spans + labelled steps."""
    out = _empty_tokens()
    if not output:
        return out
    text, proposed = _proposed_calls(output)
    text_tokens(text, out)
    for match in _FENCE.finditer(text):
        language = match.group(1).strip().lower()
        shell = language in ("bash", "sh", "shell", "console", "zsh", "terminal")
        out["command"] |= command_tokens(match.group(2), known_only=not shell)
    for match in _INLINE.finditer(text):
        out["command"] |= command_tokens(match.group(1), known_only=True)
    for match in _DOLLAR_LINE.finditer(text):
        out["command"] |= command_tokens(match.group(1))
    for match in _LABEL_LINE.finditer(text):
        line = _LEAD_VERB.sub("", match.group(1).strip().strip("`* "))
        out["command"] |= command_tokens(line.replace("`", " "), known_only=True)
    out["command"] |= prose_command_tokens(text)
    for call in proposed:
        for kind, values in call_tokens(call).items():
            out[kind] |= values
    return out


def _command_pattern(token: str) -> re.Pattern[str]:
    words = token.split()
    head = words[0]
    head_pattern = (r"python[\d.]*" if head == "python" else r"pip[\d.]*" if head == "pip"
                    else re.escape(head))
    body = head_pattern
    for word in words[1:]:
        body += (r"\s+" + re.escape(word)) if word.startswith("-") else (
            r"(?:\s+-\S+){0,3}\s+" + re.escape(word))
    return re.compile(r"(?<![\w./-])" + body + r"(?![\w-])")


def token_present(kind: str, token: str, text: str | None, commands: set[str] | None = None) -> bool:
    """Lexical presence of a token in text, with kind-specific boundaries."""
    if not text:
        return bool(commands and kind == "command" and token in commands)
    if kind == "command":
        if commands is not None and token in commands:
            return True
        return bool(_command_pattern(token).search(text))
    if kind == "url":
        return token in text
    if kind == "identifier":
        pattern = r"(?<![\w])" + re.escape(token) + r"(?![\w])"
    elif kind == "option":
        pattern = r"(?<![\w-])" + re.escape(token) + r"(?![\w-])"
    else:
        # A trailing sentence period is fine; "x.py" inside "x.py.bak" is not a mention.
        pattern = r"(?<![\w.@+-])" + re.escape(token) + r"(?![\w@+-]|\.\w)"
    return bool(re.search(pattern, text))


def _paths_match(left: str, right: str) -> bool:
    return left == right or left.endswith("/" + right) or right.endswith("/" + left)


def no_op_marker(output: str | None) -> str | None:
    if not isinstance(output, str):
        return None
    value = output.strip().strip("`*\"' ").rstrip(".").strip("`*\"' ")
    return value.upper() if value.upper() in NO_OP_MARKERS else None


def decisive_token(kind: str, token: str) -> bool:
    """Whether an overlapping token may decide a linkage label (never a lone option/utility)."""
    if kind == "option":
        return False
    if kind == "command":
        return token not in _GENERIC_COMMANDS
    return kind in ("path", "identifier", "url")


class _Corpus:
    """Plain text + command tokens of a JSON value, for lexical presence checks."""

    def __init__(self, value: Any):
        strings: list[str] = []
        commands: set[str] = set()
        for key, text in walk_strings(value):
            strings.append(text)
            if key in ("command", "cmd"):
                commands |= command_tokens(text)
        self.text = "\n".join(strings)
        self.commands = commands | prose_command_tokens(self.text)
        for match in _INLINE.finditer(self.text):
            self.commands |= command_tokens(match.group(1), known_only=True)

    def has(self, kind: str, token: str) -> bool:
        return token_present(kind, token, self.text, self.commands)


# ---------------------------------------------------------------------------
# Strict write classifier for first_modify (analysis-own; the ledger hint is not used)
# ---------------------------------------------------------------------------

_WRITE_TOOLS = frozenset({"write", "edit", "multiedit", "notebookedit"})
_NULL_TARGETS = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty"})
_FD_TARGET = re.compile(r"^(?:/dev/fd/\d+|/proc/self/fd/\d+)$")
_FD_DUP = re.compile(r"^(?:\d+-?|-)$")
_OUTPUT_REDIRECTS = frozenset({">", ">>", ">|", "&>", "&>>", "<>"})
_INPUT_REDIRECTS = frozenset({"<", "<<", "<<-", "<<<", "<&"})
_REDIRECT_OPS = ("<<<", "<<-", "<<", "<&", "<>", "<", ">>", ">|", ">&", ">")
_PREFIX_WORDS = frozenset({"sudo", "doas", "nohup", "time", "command", "builtin", "exec", "nice", "stdbuf",
                           "env", "unbuffer", "!", "{", "then", "else", "elif", "do", "if", "while",
                           "until", "timeout", "xargs", "ionice", "nocache"})
_PREFIX_OPTION_ARGS = {
    "sudo": frozenset({"-u", "-g", "-C", "-h", "-p", "-U", "-r", "-t", "-D", "-R"}),
    "doas": frozenset({"-u", "-C"}), "nice": frozenset({"-n"}),
    "env": frozenset({"-u", "-C", "-S", "--unset", "--chdir"}),
    "timeout": frozenset({"-s", "-k", "--signal", "--kill-after"}),
    "xargs": frozenset({"-I", "-n", "-L", "-P", "-d", "-E", "-s", "-a", "--max-args", "--max-lines",
                        "--max-procs", "--delimiter", "--arg-file", "--replace"}),
    "ionice": frozenset({"-c", "-n", "-p"}), "time": frozenset({"-f", "-o"}),
}
_FS_WRITE = frozenset({"mv", "cp", "rm", "rmdir", "mkdir", "touch", "ln", "chmod", "chown", "chgrp",
                       "truncate", "shred", "unlink", "install", "mkfifo", "mknod", "split", "csplit",
                       "setfacl", "chattr", "rename"})
_COMPRESSORS = frozenset({"gzip", "gunzip", "bzip2", "bunzip2", "xz", "unxz", "zstd", "unzstd", "lz4",
                          "lzma", "unlzma"})
_SHELLS = frozenset({"bash", "sh", "zsh", "dash", "ksh", "su"})
_INTERPRETERS = frozenset({"python", "node", "deno", "bun", "php", "Rscript", "R", "julia", "lua", "awk",
                           "gawk", "mawk", "nawk", "perl", "ruby", "osascript", "tclsh", "java", "ocaml",
                           "ghci"})
_SQL_CLIENTS = frozenset({"sqlite3", "psql", "mysql", "mariadb", "mongo", "mongosh", "redis-cli", "duckdb",
                          "clickhouse-client"})
_BUILD_TOOLS = frozenset({"make", "cmake", "ninja", "meson", "gcc", "g++", "cc", "c++", "clang", "clang++",
                          "javac", "rustc", "cargo", "go", "mvn", "gradle", "dotnet", "cython", "nvcc",
                          "pytest", "tox", "npx", "ocamlfind", "ocamlopt", "ocamlc", "dune", "ghc", "f2py",
                          "ld", "npm", "yarn", "pnpm", "uv", "poetry", "bundle", "rake", "opam"})
_SYSTEM_WRITE = frozenset({"useradd", "usermod", "userdel", "groupadd", "groupdel", "groupmod", "passwd",
                           "chpasswd", "adduser", "deluser", "addgroup", "delgroup"})
_PACKAGE_WRITES = {
    "pip": frozenset({"install", "uninstall", "download", "wheel"}),
    "pipx": frozenset({"install", "uninstall", "inject", "reinstall", "upgrade"}),
    "uv": frozenset({"add", "remove", "sync", "lock", "venv", "init"}),
    "apt": frozenset({"install", "remove", "purge", "autoremove", "upgrade", "full-upgrade", "dist-upgrade",
                      "reinstall"}),
    "apt-get": frozenset({"install", "remove", "purge", "autoremove", "upgrade", "dist-upgrade", "reinstall"}),
    "yum": frozenset({"install", "remove", "erase", "update", "upgrade", "reinstall", "downgrade"}),
    "dnf": frozenset({"install", "remove", "erase", "update", "upgrade", "reinstall", "downgrade"}),
    "apk": frozenset({"add", "del", "upgrade", "fix"}),
    "brew": frozenset({"install", "uninstall", "reinstall", "upgrade", "remove", "rm", "link", "unlink", "tap"}),
    "npm": frozenset({"install", "i", "ci", "uninstall", "remove", "rm", "un", "add", "update", "up", "link",
                      "init", "prune", "dedupe"}),
    "yarn": frozenset({"add", "install", "remove", "upgrade", "init", "link"}),
    "pnpm": frozenset({"add", "install", "i", "remove", "rm", "update", "up", "link", "init", "prune"}),
    "cargo": frozenset({"add", "install", "remove", "rm", "new", "init", "fix", "update", "uninstall"}),
    "gem": frozenset({"install", "uninstall", "update"}),
    "bundle": frozenset({"install", "add", "update", "remove"}),
    "go": frozenset({"get", "install"}),
    "conda": frozenset({"install", "create", "remove", "uninstall", "update", "upgrade"}),
    "mamba": frozenset({"install", "create", "remove", "uninstall", "update", "upgrade"}),
    "micromamba": frozenset({"install", "create", "remove", "uninstall", "update"}),
    "poetry": frozenset({"add", "remove", "install", "lock", "init", "new", "update", "sync"}),
    "composer": frozenset({"install", "require", "remove", "update", "create-project"}),
    "opam": frozenset({"install", "remove", "uninstall", "init", "switch", "upgrade", "pin", "reinstall"}),
    "rustup": frozenset({"install", "update", "default", "toolchain", "target", "component"}),
    "snap": frozenset({"install", "remove", "refresh"}),
    "cabal": frozenset({"install", "init"}), "stack": frozenset({"install", "new", "init"}),
    "dotnet": frozenset({"add", "new", "remove", "restore", "tool"}),
}
_SED_INPLACE = re.compile(r"^(?:-[nErsuz]*i|--in-place)")
_PERL_INPLACE = re.compile(r"^-[npaslwTtcU0-9]*i")
_TAR_LONG_WRITE = frozenset({"--extract", "--get", "--create", "--append", "--update", "--delete",
                             "--catenate", "--concatenate"})
_GIT_GLOBAL_ARGS = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env",
                              "--super-prefix"})
_GIT_ALWAYS_WRITE = frozenset({
    "commit", "merge", "rebase", "reset", "checkout", "switch", "cherry-pick", "revert", "rm", "mv", "add",
    "gc", "prune", "am", "filter-branch", "filter-repo", "update-ref", "update-index", "restore", "init",
    "clone", "pull", "fetch", "push", "repack", "pack-refs", "replace", "merge-file", "read-tree",
    "write-tree", "commit-tree", "mktree", "mktag", "unpack-objects", "index-pack", "update-server-info",
    "maintenance", "prune-packed", "rerere", "fast-import", "clean"})
_GIT_DRY_RUN_LONG = frozenset({"add", "rm", "mv", "clean", "commit", "push", "fetch", "prune"})
_GIT_DRY_RUN_SHORT_N = frozenset({"add", "rm", "mv", "clean", "prune", "push"})
_GIT_SUBCOMMAND_WRITES = {
    "reflog": frozenset({"expire", "delete"}),
    "remote": frozenset({"add", "remove", "rm", "rename", "set-url", "set-head", "set-branches", "prune",
                         "update"}),
    "worktree": frozenset({"add", "remove", "prune", "move", "lock", "unlock", "repair"}),
    "submodule": frozenset({"add", "update", "init", "deinit", "sync", "absorbgitdirs", "set-branch",
                            "set-url"}),
    "notes": frozenset({"add", "append", "copy", "edit", "merge", "prune", "remove"}),
    "lfs": frozenset({"install", "track", "untrack", "pull", "fetch", "checkout", "migrate", "prune",
                      "uninstall"}),
    "sparse-checkout": frozenset({"set", "add", "init", "disable", "reapply"}),
    "bundle": frozenset({"create", "unbundle"}),
}
_GIT_BRANCH_LIST = frozenset({"-a", "-r", "-l", "--list", "-v", "-vv", "--all", "--remotes", "--contains",
                              "--no-contains", "--merged", "--no-merged", "--points-at", "--show-current",
                              "--format", "--sort", "--column"})
_GIT_TAG_LIST = frozenset({"-l", "--list", "-n", "--contains", "--no-contains", "--points-at", "--merged",
                           "--no-merged", "-v", "--verify", "--sort", "--format", "--column"})
_GIT_CONFIG_ARGS = frozenset({"--file", "-f", "--blob", "--type", "--default", "--comment"})


def _skip_balanced(text: str, start: int, open_char: str = "(", close_char: str = ")") -> int:
    """Index just after the group that opens at ``start``."""
    depth = 0
    for j in range(start, len(text)):
        if text[j] == open_char:
            depth += 1
        elif text[j] == close_char:
            depth -= 1
            if depth == 0:
                return j + 1
    return len(text)


def _skip_heredocs(text: str, start: int, pending: Sequence[tuple[str, bool]]) -> int:
    i = start
    for delimiter, strip_tabs in pending:
        while i < len(text):
            end = text.find("\n", i)
            line = text[i:] if end < 0 else text[i:end]
            i = len(text) if end < 0 else end + 1
            if (line.lstrip("\t") if strip_tabs else line).rstrip() == delimiter:
                break
    return i


def shell_simple_commands(text: str | None) -> list[tuple[list[tuple[str, bool]], list[tuple[str, str | None]]]]:
    """Split shell text into simple commands of (words, redirections).

    A deliberately small lexer, not a parser: a quoted string is one opaque word
    (its text is kept, never scanned for operators), heredoc bodies and comments
    are dropped, and ``[[ ]]``/``(( ))`` comparisons are not redirections.
    """
    text = text or ""
    tokens: list[tuple[str, str, bool]] = []
    heredocs: list[tuple[str, bool]] = []
    word: list[str] = []
    active = quoted = False
    delimiter: bool | None = None  # strip_tabs flag while a heredoc delimiter word is expected
    test_depth = 0

    def flush() -> None:
        nonlocal word, active, quoted, delimiter, test_depth
        if not active:
            return
        value = "".join(word)
        if delimiter is not None:
            heredocs.append((value, delimiter))
            tokens.append(("heredoc", value, True))
            delimiter = None
        else:
            if not quoted and value == "[[":
                test_depth += 1
            elif not quoted and value == "]]" and test_depth:
                test_depth -= 1
            tokens.append(("word", value, quoted))
        word, active, quoted = [], False, False

    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\":
            if i + 1 < n and text[i + 1] == "\n":
                i += 2
                continue
            if i + 1 < n:
                word.append(text[i + 1])
                active = True
            i += 2
            continue
        if c == "'":
            end = text.find("'", i + 1)
            end = n if end < 0 else end
            word.append(text[i + 1:end])
            active = quoted = True
            i = end + 1
            continue
        if c == '"':
            j, buffer = i + 1, []
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n and text[j + 1] in '"\\$`\n':
                    buffer.append(text[j + 1])
                    j += 2
                    continue
                buffer.append(text[j])
                j += 1
            word.append("".join(buffer))
            active = quoted = True
            i = j + 1
            continue
        if c == "$" and i + 1 < n:
            following = text[i + 1]
            if following == "'":
                j, buffer = i + 2, []
                while j < n and text[j] != "'":
                    step = 2 if text[j] == "\\" and j + 1 < n else 1
                    buffer.append(text[j:j + step])
                    j += step
                word.append("".join(buffer))
                active = quoted = True
                i = j + 1
                continue
            if text.startswith("$((", i):
                i = _skip_balanced(text, i + 1)
                word.append("0")
                active = True
                continue
            if following == "(":
                flush()
                tokens.append(("op", "$(", False))
                i += 2
                continue
            if following == "{":
                j = _skip_balanced(text, i + 1, "{", "}")
                word.append(text[i:j])
                active = True
                i = j
                continue
        if c == "`":
            flush()
            tokens.append(("op", "`", False))
            i += 1
            continue
        if c == "#" and not active:
            end = text.find("\n", i)
            i = n if end < 0 else end
            continue
        if c == "\n":
            flush()
            tokens.append(("op", "\n", False))
            i += 1
            if heredocs:
                i = _skip_heredocs(text, i, heredocs)
                heredocs.clear()
            continue
        if c in " \t\r":
            flush()
            i += 1
            continue
        if c in "<>":
            if test_depth:  # comparison inside [[ ]]
                word.append(c)
                active = True
                i += 1
                continue
            if i + 1 < n and text[i + 1] == "(":  # process substitution
                flush()
                tokens.append(("op", "(", False))
                i += 2
                continue
            if active and not quoted and "".join(word).isdigit():
                word, active = [], False  # an fd number belongs to the redirection
            else:
                flush()
            operator = next(op for op in _REDIRECT_OPS if text.startswith(op, i))
            i += len(operator)
            tokens.append(("redir", operator, False))
            if operator in ("<<", "<<-"):
                delimiter = operator == "<<-"
            continue
        if c == "&":
            flush()
            for operator, kind in (("&&", "op"), ("&>>", "redir"), ("&>", "redir"), ("&", "op")):
                if text.startswith(operator, i):
                    tokens.append((kind, operator, False))
                    i += len(operator)
                    break
            continue
        if c == "|":
            flush()
            operator = "||" if text.startswith("||", i) else "|&" if text.startswith("|&", i) else "|"
            tokens.append(("op", operator, False))
            i += len(operator)
            continue
        if c == ";":
            flush()
            operator = next(op for op in (";;&", ";;", ";&", ";") if text.startswith(op, i))
            tokens.append(("op", operator, False))
            i += len(operator)
            continue
        if c == "(":
            flush()
            if text.startswith("((", i):  # arithmetic command: never a redirection
                i = _skip_balanced(text, i)
                continue
            tokens.append(("op", "(", False))
            i += 1
            continue
        if c == ")":
            flush()
            tokens.append(("op", ")", False))
            i += 1
            continue
        word.append(c)
        active = True
        i += 1
    flush()

    commands: list[tuple[list[tuple[str, bool]], list[tuple[str, str | None]]]] = []
    words: list[tuple[str, bool]] = []
    redirects: list[tuple[str, str | None]] = []
    pending: str | None = None
    for kind, value, flag in tokens + [("op", "\n", False)]:
        if kind == "op":
            if pending is not None:
                redirects.append((pending, None))
                pending = None
            if words or redirects:
                commands.append((words, redirects))
            words, redirects = [], []
        elif kind == "redir":
            if pending is not None:
                redirects.append((pending, None))
            pending = value
        elif kind == "heredoc":
            redirects.append((pending or "<<", None))
            pending = None
        elif pending is not None:
            redirects.append((pending, value))
            pending = None
        else:
            words.append((value, flag))
    return commands


def _short_has(arg: str, letters: str) -> bool:
    return arg.startswith("-") and not arg.startswith("--") and any(ch in arg[1:] for ch in letters)


def _command_head(values: Sequence[str]) -> tuple[str | None, list[str], bool, str | None]:
    i, via_xargs = 0, False
    while i < len(values):
        word = values[i]
        if _ASSIGN.match(word):
            i += 1
            continue
        if word not in _PREFIX_WORDS:
            break
        via_xargs = via_xargs or word == "xargs"
        takes = _PREFIX_OPTION_ARGS.get(word, frozenset())
        i += 1
        while i < len(values) and ((values[i].startswith("-") and values[i] != "-")
                                   or (word == "env" and _ASSIGN.match(values[i]))):
            option = values[i]
            i += 1
            if option in takes and i < len(values):
                i += 1
        if word == "timeout" and i < len(values) and _DURATION.match(values[i]):
            i += 1
    if i >= len(values):
        return None, [], via_xargs, None
    return _normalize_command(values[i]), list(values[i + 1:]), via_xargs, values[i]


def _package_write(head: str, args: Sequence[str]) -> bool:
    if head == "dpkg":
        return any(a in ("-i", "-r", "-P", "--install", "--remove", "--purge", "--unpack", "--configure")
                   for a in args)
    if head == "pacman":
        return any(re.match(r"^-[SRU]", a) for a in args)
    if head == "nix-env":
        return any(a in ("-i", "-e", "-u", "--install", "--uninstall", "--upgrade") for a in args)
    positional = [a for a in args if not a.startswith("-")]
    if not positional:
        return False
    sub = positional[0]
    if head == "uv":
        if sub == "pip":
            return len(positional) > 1 and positional[1] in ("install", "uninstall", "sync")
        if sub in ("tool", "python"):
            return len(positional) > 1 and positional[1] in ("install", "uninstall", "upgrade")
    if head == "go" and sub == "mod":
        return len(positional) > 1 and positional[1] in ("tidy", "init", "download", "vendor", "edit")
    return sub in _PACKAGE_WRITES.get(head, ())


def _tar_write(args: Sequence[str]) -> bool:
    for j, arg in enumerate(args):
        if arg.startswith("--"):
            if arg.split("=", 1)[0] in _TAR_LONG_WRITE:
                return True
        elif arg.startswith("-"):
            if set(arg[1:]) & set("xcruA"):
                return True
        elif j == 0 and arg.isalpha() and set(arg) & set("xcruA"):
            return True  # old-style "tar xzf"
    return False


def _compress_write(args: Sequence[str]) -> bool:
    if any(a in ("--stdout", "--to-stdout", "--test", "--list", "--help", "--version") for a in args):
        return False
    if any(_short_has(a, "ctlh") for a in args):
        return False
    return any(not a.startswith("-") for a in args)


def _git_write(args: Sequence[str]) -> tuple[str | None, str | None]:
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 2 if args[i] in _GIT_GLOBAL_ARGS else 1
    if i >= len(args):
        return None, None
    sub, rest = args[i], list(args[i + 1:])
    flags = [a for a in rest if a.startswith("-") and a != "-"]
    positional = [a for a in rest if not a.startswith("-") or a == "-"]
    names = {f.split("=", 1)[0] for f in flags}
    reason = (f"git {sub}", None)
    if sub in _GIT_DRY_RUN_LONG and "--dry-run" in names:
        return None, None
    if sub in _GIT_DRY_RUN_SHORT_N and any(_short_has(f, "n") for f in flags):
        return None, None
    if sub in _GIT_ALWAYS_WRITE:
        if sub in ("checkout", "switch", "restore") and not rest:
            return None, None
        return reason
    if sub == "stash":
        return (None, None) if positional[:1] in (["list"], ["show"]) else reason
    if sub in _GIT_SUBCOMMAND_WRITES:
        return reason if positional[:1] and positional[0] in _GIT_SUBCOMMAND_WRITES[sub] else (None, None)
    if sub == "branch":
        if (names & {"--delete", "--move", "--copy", "--force", "--set-upstream-to", "--unset-upstream",
                     "--edit-description"} or any(_short_has(f, "dDmMcCfu") for f in flags)):
            return reason
        return reason if positional and not names & _GIT_BRANCH_LIST else (None, None)
    if sub == "tag":
        if (names & {"--delete", "--annotate", "--sign", "--force", "--message", "--file", "--local-user"}
                or any(_short_has(f, "dasumFf") for f in flags)):
            return reason
        return reason if positional and not names & _GIT_TAG_LIST else (None, None)
    if sub == "config":
        if names & {"--unset", "--unset-all", "--add", "--replace-all", "--rename-section", "--remove-section",
                    "--edit"} or "-e" in flags:
            return reason
        if names & {"--get", "--get-all", "--get-regexp", "--get-urlmatch", "-l", "--list", "--get-color",
                    "--get-colorbool"}:
            return None, None
        values, skip = [], False
        for arg in rest:
            if skip:
                skip = False
            elif arg in _GIT_CONFIG_ARGS:
                skip = True
            elif not arg.startswith("-"):
                values.append(arg)
        if values[:1] and values[0] in ("set", "unset", "rename-section", "remove-section", "edit"):
            return reason
        if values[:1] and values[0] in ("get", "list"):
            return None, None
        return reason if len(values) >= 2 else (None, None)
    if sub == "apply":
        if "--check" in names or (names & {"--stat", "--numstat", "--summary"} and "--apply" not in names):
            return None, None
        return reason
    if sub == "hash-object":
        return reason if "-w" in flags else (None, None)
    if sub == "symbolic-ref":
        return reason if (len(positional) >= 2 or "-d" in flags or "--delete" in names) else (None, None)
    if sub == "archive":
        return reason if ("--output" in names or "-o" in flags) else (None, None)
    if sub == "format-patch":
        return (None, None) if "--stdout" in names else reason
    if sub == "bisect":
        return (None, None) if positional[:1] and positional[0] in ("log", "view", "visualize") else reason
    return None, None


def _find_write(args: Sequence[str], depth: int) -> tuple[str | None, str | None]:
    if "-delete" in args:
        return "file_utility:find -delete", None
    for j, arg in enumerate(args):
        if arg in ("-exec", "-execdir", "-ok", "-okdir"):
            sub: list[str] = []
            for item in args[j + 1:]:
                if item in (";", "+"):
                    break
                sub.append(item)
            head, rest, _, raw = _command_head(sub)
            if head is not None:
                write, opaque = _head_write(head, rest, True, raw or head, False, depth + 1)
                if write or opaque:
                    return write, opaque
    return None, None


def _head_write(head: str, args: Sequence[str], via_xargs: bool, raw_head: str, stdin_input: bool,
                depth: int) -> tuple[str | None, str | None]:
    """(write reason, unclassified-execution reason) of one simple command."""
    positional = [a for a in args if not a.startswith("-") or a == "-"]
    if head == "eval":
        return _shell_write(" ".join(args), depth + 1) if depth < 3 else (None, "script")
    if head in _SHELLS:
        for j, arg in enumerate(args):
            if arg == "-c" or (_short_has(arg, "c") and not arg.startswith("--")):
                if j + 1 < len(args) and depth < 3:
                    return _shell_write(args[j + 1], depth + 1)
                return None, "script"
        return (None, "script") if (positional or stdin_input) else (None, None)
    if head in _FS_WRITE:
        if any(a in ("--help", "--version") for a in args):
            return None, None
        return (f"file_utility:{head}", None) if (positional or via_xargs) else (None, None)
    if head == "rsync":
        if "--dry-run" in args or any(_short_has(a, "n") for a in args):
            return None, None
        return ("file_utility:rsync", None) if positional else (None, None)
    if head == "dd":
        targets = [a[3:] for a in args if a.startswith("of=")]
        return ("file_utility:dd", None) if any(t not in _NULL_TARGETS for t in targets) else (None, None)
    if head == "patch":
        return (None, None) if "--dry-run" in args else ("file_utility:patch", None)
    if head == "tee":
        files = [a for a in positional if a not in _NULL_TARGETS and a != "-"]
        return ("file_utility:tee", None) if files else (None, None)
    if head == "sed":
        return ("file_utility:sed -i", None) if any(_SED_INPLACE.match(a) for a in args) else (None, None)
    if head in ("perl", "ruby") and any(_PERL_INPLACE.match(a) for a in args):
        return f"file_utility:{head} -i", None
    if head == "tar":
        return ("archive:tar", None) if _tar_write(args) else (None, None)
    if head == "unzip":
        if any(_short_has(a, "ltvZpc") for a in args):
            return None, None
        return ("archive:unzip", None) if positional else (None, None)
    if head == "7z":
        return ("archive:7z", None) if positional[:1] and positional[0] in ("a", "x", "e", "u", "d", "rn") \
            else (None, None)
    if head in _COMPRESSORS:
        return (f"archive:{head}", None) if _compress_write(args) else (None, None)
    if head == "find":
        return _find_write(args, depth)
    if head == "git":
        return _git_write(args)
    if head == "python":
        if "-m" in args:
            j = list(args).index("-m")
            module = args[j + 1] if j + 1 < len(args) else ""
            if module == "pip":
                return ("package:pip", None) if _package_write("pip", args[j + 2:]) else (None, None)
            if module in ("venv", "virtualenv", "ensurepip"):
                return f"environment:python -m {module}", None
        return None, "interpreter"
    if (head in _PACKAGE_WRITES or head in ("dpkg", "pacman", "nix-env")) and _package_write(head, args):
        return f"package:{head}", None
    if head in _SYSTEM_WRITE:
        return f"system:{head}", None
    if head == "crontab":
        return (None, None) if "-l" in args else ("system:crontab", None)
    if head in _INTERPRETERS:
        return None, "interpreter"
    if head in _SQL_CLIENTS:
        return (None, "sql_client") if (len(positional) > 1 or stdin_input) else (None, None)
    if head in _BUILD_TOOLS:
        return None, "build_or_test"
    if "/" in raw_head or _has_extension(head):
        return None, "script"
    return None, None


def _simple_write(words: Sequence[tuple[str, bool]], redirects: Sequence[tuple[str, str | None]],
                  depth: int) -> tuple[str | None, str | None]:
    for operator, target in redirects:
        if target is None:
            continue
        if operator in _OUTPUT_REDIRECTS or (operator == ">&" and not _FD_DUP.match(target)):
            if target in _NULL_TARGETS or _FD_TARGET.match(target):
                continue
            return "shell_redirect", None
    head, args, via_xargs, raw_head = _command_head([w for w, _ in words])
    if head is None:
        return None, None
    stdin_input = any(operator in _INPUT_REDIRECTS for operator, _ in redirects)
    return _head_write(head, args, via_xargs, raw_head or head, stdin_input, depth)


def _shell_write(text: str, depth: int = 0) -> tuple[str | None, str | None]:
    write = opaque = None
    for words, redirects in shell_simple_commands(text):
        found, unclassified = _simple_write(words, redirects, depth)
        if found and write is None:
            write = found
        if unclassified and opaque is None:
            opaque = unclassified
    return write, opaque


def shell_write(command: str | None) -> tuple[str | None, str | None]:
    """(write reason, unclassified reason) for a shell command; a lexical heuristic.

    A write is shell-level only: output redirection to a real file, file
    utilities (``mv``/``cp``/``rm``/``mkdir``/``touch``/``chmod``/``ln``/``tee``,
    ``sed -i``/``perl -i``, archive extraction), git *write* subcommands, package
    installs and account changes. Quoted strings and heredoc bodies are opaque,
    so ``python -c "...->..."`` or ``awk '$1 > 5'`` are not writes; writes made
    by interpreter code, SQL clients, scripts or builds are not detected and are
    returned as the unclassified reason instead.
    """
    return _shell_write(command or "", 0)


def call_write_class(call: Mapping[str, Any] | None) -> dict[str, str | None]:
    """Strict write class of one native tool call (Write/Edit/MultiEdit/NotebookEdit or shell)."""
    name, args = _parse_arguments(call)
    lowered = (name or "").lower()
    if lowered in _WRITE_TOOLS:
        return {"write": f"tool:{name}", "unclassified": None}
    if lowered in _BASH_TOOLS:
        command = args.get("command", args.get("cmd")) if isinstance(args, Mapping) else args
        if isinstance(command, str):
            write, opaque = shell_write(command)
            return {"write": write, "unclassified": None if write else opaque}
        return {"write": None, "unclassified": "unparsed_arguments"}
    return {"write": None, "unclassified": None}


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

_INDEXED = re.compile(r"^(request|effective-request|response|state-before)-(\d+)\.json$")
_JOB_ID = re.compile(r"^rep(\d+)-(.+)$")


def _read_json(path: Path | None) -> Any:
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _mapping(value: Any) -> dict[str, Any] | None:
    return dict(value) if isinstance(value, Mapping) else None


def _read_jsonl(path: Path) -> tuple[list[Any] | None, int]:
    """Rows of a JSONL file (None when absent) and its malformed line count."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None, 0
    rows, malformed = [], 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            malformed += 1
    return rows, malformed


def _control_files(control: Path) -> dict[str, dict[int, Path]]:
    found: dict[str, dict[int, Path]] = {"request": {}, "effective-request": {}, "response": {}}
    if control.is_dir():
        for path in control.iterdir():
            match = _INDEXED.match(path.name)
            if match and match.group(1) in found:
                found[match.group(1)][int(match.group(2))] = path
    return found


def _number(value: Any) -> float | None:
    if type(value) in (int, float) and math.isfinite(value):
        return float(value)
    return None


def _count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _mean(values: Iterable[Any]) -> float | None:
    items = [v for v in (_number(x) for x in values) if v is not None]
    return round(statistics.fmean(items), 6) if items else None


def _median(values: Iterable[Any]) -> float | None:
    items = [v for v in (_number(x) for x in values) if v is not None]
    return round(statistics.median(items), 6) if items else None


def _dist(values: Iterable[Any]) -> dict[str, Any]:
    items = [v for v in (_number(x) for x in values) if v is not None]
    return {"n": len(items), "median": _median(items), "mean": _mean(items)}


def _sum_or_none(values: Iterable[Any]) -> float | int | None:
    items = [v for v in values if type(v) in (int, float) and math.isfinite(v)]
    return sum(items) if items else None


def _sorted_counts(counter: Mapping[str, int]) -> dict[str, int]:
    return {key: counter[key] for key in sorted(counter, key=str)}


def _usage(value: Any) -> dict[str, int | None]:
    source = value if isinstance(value, Mapping) else {}
    return {key: _count(source.get(key)) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}


def _cached_tokens(usage: Any, record: Any = None) -> tuple[int | None, str | None]:
    """Prompt tokens served from cache, when the server reported them (else null)."""
    usage = usage if isinstance(usage, Mapping) else {}
    details = usage.get("prompt_tokens_details")
    if isinstance(details, Mapping) and _count(details.get("cached_tokens")) is not None:
        return details["cached_tokens"], "usage.prompt_tokens_details.cached_tokens"
    if _count(usage.get("cached_tokens")) is not None:
        return usage["cached_tokens"], "usage.cached_tokens"
    record_timings = record.get("timings") if isinstance(record, Mapping) else None
    for name, source in (("usage.timings", usage.get("timings")), ("timings", record_timings)):
        if isinstance(source, Mapping) and _count(source.get("cache_n")) is not None:
            return source["cache_n"], f"{name}.cache_n"
    return None, None


def _signature(call: Mapping[str, Any]) -> tuple[str | None, str]:
    name, args = _parse_arguments(call)
    if isinstance(args, str) or args is None:
        canonical = args or ""
    else:
        canonical = json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return name, canonical


def _digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True,
                                     default=str).encode()).hexdigest()[:16]


def _call_unit(call: Mapping[str, Any]):
    """Classify one D12 call with the Evidence Ledger heuristics (a routing hint only)."""
    call_id = call.get("id") if isinstance(call.get("id"), str) else "__analysis_call__"
    copy = {**dict(call), "id": call_id}
    ledger = build_ledger([{"role": "assistant", "content": "", "tool_calls": [copy]},
                           {"role": "tool", "tool_call_id": call_id, "content": ""}], [])
    return ledger.exchanges[0] if ledger.exchanges else None


def _repeat_summary(items: Sequence[tuple[str | None, str, int | None]] | None) -> dict[str, Any] | None:
    """items: (tool_name, canonical_arguments, request_index) in order; None = no source."""
    if items is None:
        return None
    groups: dict[tuple[str | None, str], list[int | None]] = {}
    for name, canonical, index in items:
        groups.setdefault((name, canonical), []).append(index)
    repeated = {key: idx for key, idx in groups.items() if len(idx) > 1}
    by_tool: Counter[str] = Counter()
    for (name, _), idx in repeated.items():
        by_tool[str(name)] += len(idx) - 1
    return {
        "calls": len(items),
        "repeated_call_count": sum(len(idx) - 1 for idx in repeated.values()),
        "distinct_repeated_signatures": len(repeated),
        "by_tool": _sorted_counts(by_tool),
        "signatures": [{"tool_name": name, "signature_sha256_16": _digest(name, canonical),
                        "occurrences": len(idx), "request_indices": idx}
                       for (name, canonical), idx in repeated.items()],
    }


def tool_identity() -> dict[str, Any]:
    """This analysis tool's identity, so every table states the hash it was produced with."""
    try:
        sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except OSError:
        sha = None
    return {"module": "collective_context.analysis", "file": "collective_context/analysis.py", "sha256": sha,
            "default_k": DEFAULT_K, "write_classifier": WRITE_CLASSIFIER_VERSION,
            "attempt_schema": ATTEMPT_SCHEMA, "matrix_schema": MATRIX_SCHEMA}


# ---------------------------------------------------------------------------
# Expert packets: given refs and their lexical features
# ---------------------------------------------------------------------------

_EXCHANGE_LISTS = ("completed_tool_exchanges", "recent_completed_tool_exchanges", "shard_evidence_excerpts")


def _exchange_ref(exchange: Mapping[str, Any]) -> str | None:
    if isinstance(exchange.get("evidence_ref"), str):
        return exchange["evidence_ref"]
    result = exchange.get("result") if isinstance(exchange.get("result"), Mapping) else {}
    call_id = result.get("tool_call_id")
    if isinstance(call_id, str):
        return f"tool:{call_id}"
    index = exchange.get("history_index", exchange.get("context_index"))
    return f"tool@{index}" if type(index) is int else None


def packet_index(packet: Any) -> dict[str, dict[str, Any]]:
    """ref -> {"given_as": raw|summarized, "kind", "entries": [...]} as shown in the packet."""
    index: dict[str, dict[str, Any]] = {}
    if not isinstance(packet, Mapping):
        return index

    def add(ref, given_as, kind, entry):
        slot = index.setdefault(ref, {"given_as": given_as, "kind": kind, "entries": []})
        if given_as == "raw":
            slot["given_as"] = "raw"
        slot["entries"].append(entry)

    for item in packet.get("user_requirements") or []:
        if isinstance(item, Mapping) and type(item.get("request_index")) is int:
            add(f"user:{item['request_index']}", "raw", "user", item.get("message"))
    if isinstance(packet.get("latest_user_request"), Mapping):
        add("user:latest", "raw", "user", packet["latest_user_request"])
    exchanges = [e for name in _EXCHANGE_LISTS for e in (packet.get(name) or [])]
    if isinstance(packet.get("latest_tool_exchange"), Mapping):
        exchanges.append(packet["latest_tool_exchange"])
    for exchange in exchanges:
        if isinstance(exchange, Mapping):
            ref = _exchange_ref(exchange)
            if ref:
                add(ref, "raw", "tool", exchange)
    for shard in packet.get("context_shards") or []:
        for claim in (shard.get("claims") or []) if isinstance(shard, Mapping) else []:
            if (isinstance(claim, Mapping) and isinstance(claim.get("ref"), str)
                    and claim.get("status") != "requirement"):
                add(claim["ref"], "summarized", "tool", claim)
    return index


_CLAIM_TARGET = re.compile(r"^\[[^\]]*\]\s*[^:]*:\s*(.*?)\s+->\s+(?:error_signal|returned)\b", re.S)


def _ref_features(ref: str, slot: Mapping[str, Any] | None, cap: int = 200) -> dict[str, set[str]]:
    features: dict[str, set[str]] = {"path": set(), "command": set(), "ref": {ref}}
    if ref.startswith("tool:") and len(ref) >= 11:
        features["ref"].add(ref[5:])
    for entry in (slot or {}).get("entries", []):
        if not isinstance(entry, Mapping):
            continue
        if "claim" in entry or ("text" in entry and "status" in entry):
            text = entry.get("text") if isinstance(entry.get("text"), str) else ""
            features["path"] |= text_tokens(text)["path"]
            match = _CLAIM_TARGET.match(text)
            if match:
                features["command"] |= command_tokens(match.group(1).replace(" ⏎ ", "\n"))
        elif "call" in entry or "result" in entry:
            tokens = call_tokens(entry.get("call"))
            features["path"] |= tokens["path"]
            features["command"] |= tokens["command"]
            result_paths = text_tokens(content_text(entry.get("result")))["path"]
            features["path"] |= set(sorted(result_paths)[:cap])
        else:  # a user requirement message
            text = content_text(entry)
            features["path"] |= set(sorted(text_tokens(text)["path"])[:cap])
            for match in _INLINE.finditer(text):
                features["command"] |= command_tokens(match.group(1), known_only=True)
    return features


def _ref_use(ref: str, given_as: str, slot, output: str, tokens: dict[str, set[str]]) -> dict[str, Any]:
    features = _ref_features(ref, slot)
    matched = []
    for path in sorted(features["path"]):
        base = path.rsplit("/", 1)[-1]
        if token_present("path", path, output) or (
                base != path and len(base) >= 5 and _has_extension(base)
                and token_present("path", base, output)):
            matched.append(f"path:{path}")
    for command in sorted(features["command"]):
        if token_present("command", command, output, tokens["command"]):
            matched.append(f"command:{command}")
    for value in sorted(features["ref"]):
        if value in output:
            matched.append(f"ref:{value}")
    kind = slot.get("kind") if isinstance(slot, Mapping) else (ref.split(":", 1)[0] if ":" in ref else None)
    return {"ref": ref, "given_as": given_as, "kind": kind, "resolved_in_packet": slot is not None,
            "feature_count": sum(len(v) for v in features.values()),
            "matched_features": matched, "used_lexical": bool(matched)}


# ---------------------------------------------------------------------------
# Per-attempt metadata: run/job directories, identity, block, infrastructure
# ---------------------------------------------------------------------------

def _ancestor_with(attempt: Path, markers: Sequence[str], stop: Path | None, levels: int) -> Path | None:
    """Nearest ancestor holding a marker file; never climbs above ``stop`` (the parent is always checked)."""
    current = attempt.parent
    for _ in range(levels):
        if any((current / m).is_file() for m in markers):
            return current
        if current.parent == current or (stop is not None and (current == stop or stop not in current.parents)):
            break
        current = current.parent
    return None


def _find_run_dir(attempt: Path, stop: Path | None = None) -> Path | None:
    return _ancestor_with(attempt, ("model-profile.json", "registration.json", "summary.json"), stop, 4)


def _find_job_dir(attempt: Path, stop: Path | None = None) -> Path | None:
    return _ancestor_with(attempt, ("job.json", "protocol.json"), stop, 3)


_PROFILE_NON_IDENTITY = re.compile(r"(?:_BASE_URL|_PORT)$")
_PROFILE_NON_IDENTITY_KEYS = frozenset({"FUSION_RUN_ID"})


def model_identity(attempt: Path, run_dir: Path | None, result: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Model environment identity from model-profile.json alone when it exists.

    endpoint.json is written only once the gateway is up, so it is used only as a
    consistency check (and as the basis when no profile exists). Endpoint-like
    fields (``*_BASE_URL``, ``*_PORT``) and the run label are not part of the identity.
    """
    profile = _mapping(_read_json(run_dir / "model-profile.json")) if run_dir is not None else None
    endpoint = _mapping(_read_json(attempt / "service" / "endpoint.json"))
    endpoint_models = None
    if endpoint is not None and isinstance(endpoint.get("configured_models"), Mapping):
        endpoint_models = {actor: (item.get("model") if isinstance(item, Mapping) else None)
                           for actor, item in sorted(endpoint["configured_models"].items())}
    if profile is not None:
        variant = profile.get("FUSION_MODEL_VARIANT", "reference_baseline")
        fields = {k: v for k, v in sorted(profile.items())
                  if not (_PROFILE_NON_IDENTITY.search(str(k)) or k in _PROFILE_NON_IDENTITY_KEYS)}
        configured = {actor: profile[f"V0948_{actor}_MODEL"] for actor in MODEL_ACTORS
                      if f"V0948_{actor}_MODEL" in profile} or None
        basis, material = "model-profile.json", {"model_variant": variant, "profile_fields": fields}
    elif endpoint is not None:
        variant, fields, configured = endpoint.get("model_variant"), None, endpoint_models
        basis, material = "endpoint.json", {"model_variant": variant, "configured_models": configured}
    else:
        variant = fields = configured = basis = material = None
    mismatches: list[str] = []
    if profile is not None and endpoint is not None:
        if endpoint.get("model_variant") is not None and endpoint.get("model_variant") != variant:
            mismatches.append("model_variant")
        for actor, model in (endpoint_models or {}).items():
            expected = (configured or {}).get(actor)
            if expected is not None and model is not None and model != expected:
                mismatches.append(f"{actor}.model")
    key = _digest(material)
    if mismatches:
        key = _digest(material, "endpoint_mismatch", mismatches)
    return {
        "model_variant": variant, "profile_fields": fields, "configured_models": configured,
        "endpoint_configured_models": endpoint_models, "identity_basis": basis,
        "sources": [name for name, value in (("model-profile.json", profile), ("endpoint.json", endpoint))
                    if value is not None],
        "endpoint_consistent": (not mismatches) if (profile is not None and endpoint is not None) else None,
        "endpoint_mismatches": mismatches, "identity_key": key,
    }


def run_domain(result: Any, registration: Any, attempt: Path) -> dict[str, Any]:
    endpoint = _read_json(attempt / "service" / "endpoint.json")
    for source, data in (("result.json", result), ("registration.json", registration), ("endpoint.json", endpoint)):
        if isinstance(data, Mapping) and ("domain" in data or "real_llm" in data):
            return {"domain": data.get("domain"), "real_llm": data.get("real_llm"), "source": source}
    return {"domain": None, "real_llm": None, "source": None}


def _official(result: Mapping[str, Any] | None) -> dict[str, Any]:
    """Official outcome; a verifier timeout counts as not pass (preregistered), unscored stays null."""
    result = result if isinstance(result, Mapping) else {}
    verifier = result.get("official_verifier") if isinstance(result.get("official_verifier"), Mapping) else {}
    reward = result.get("reward", verifier.get("reward"))
    reward = reward if type(reward) in (int, float) and not isinstance(reward, bool) else None
    status = verifier.get("status")
    if reward is not None:
        passed = reward == 1
        outcome_class = "pass" if passed else "fail"
    elif status == "timeout":
        passed, outcome_class = False, "verifier_timeout"
    else:
        passed = None
        outcome_class = status if status == "infrastructure_error" else "unscored"
    return {"status": status, "reason": verifier.get("reason"), "reward": reward,
            "scored": passed is not None, "pass": passed, "outcome_class": outcome_class,
            "test_count": _count(verifier.get("test_count")),
            "passed_tests": _count(verifier.get("passed_tests")),
            "failed_tests": _count(verifier.get("failed_tests"))}


def _token_subtotals(attempt: Path, result: Mapping[str, Any] | None) -> dict[str, Any]:
    resources = result.get("resources") if isinstance(result, Mapping) else None
    calls, source = None, None
    if isinstance(resources, Mapping) and isinstance(resources.get("model_calls"), list):
        calls, source = resources["model_calls"], "result.resources"
    else:
        rows, _ = _read_jsonl(attempt / "service" / "observations.jsonl")
        if rows is not None:
            reports = [r.get("data") for r in rows if isinstance(r, Mapping)
                       and r.get("event_type") == "resource_cost" and isinstance(r.get("data"), Mapping)]
            if reports:
                calls = [c for report in reports for c in (report.get("model_calls") or [])]
                source = "observations.jsonl"
    summary: dict[str, Any] = {
        "source": source, "model_calls": None, "calls_missing_usage": None, "usage_complete": None,
        "prompt_tokens": None, "completion_tokens": None, "total_tokens": None, "by_actor_purpose": {},
        "d12_completion_tokens": None, "expert_completion_tokens": None,
        "result_model_tokens": result.get("model_tokens") if isinstance(result, Mapping) else None,
    }
    if calls is None:
        return summary

    def subtotal(items):
        usages = [_usage(c.get("usage")) for c in items if isinstance(c, Mapping)]
        missing = sum(any(v is None for v in u.values()) for u in usages)
        return {"model_calls": len(usages), "calls_missing_usage": missing,
                "usage_complete": bool(usages) and missing == 0,
                **{key: _sum_or_none(u[key] for u in usages)
                   for key in ("prompt_tokens", "completion_tokens", "total_tokens")}}

    summary.update(subtotal(calls))
    groups: dict[str, list[Any]] = {}
    for call in calls:
        if isinstance(call, Mapping):
            groups.setdefault(f"{call.get('actor')}/{call.get('purpose')}", []).append(call)
    summary["by_actor_purpose"] = {key: subtotal(groups[key]) for key in sorted(groups)}
    # D12 and experts separately; a group with any call lacking usage stays null (never partial).
    for field_name, selector in (("d12_completion_tokens", lambda a: a == "D12"),
                                 ("expert_completion_tokens", lambda a: a != "D12")):
        items = [c for c in calls if isinstance(c, Mapping) and selector(str(c.get("actor")))]
        sub = subtotal(items) if items else None
        summary[field_name] = (sub["completion_tokens"] if sub and sub["usage_complete"] else
                               0 if not items else None)
    return summary


def _job_metadata(job_dir: Path | None) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if job_dir is None:
        return None, None
    protocol = _mapping(_read_json(job_dir / "protocol.json"))
    job = _mapping(_read_json(job_dir / "job.json")) or {}
    job_result = _mapping(_read_json(job_dir / "result.json"))
    if job_result is not None and ("agent_status" in job_result or "assignment" in job_result):
        job_result = None  # an attempt's result, not a run_matrix job result
    after = job.get("models_after_job") if isinstance(job.get("models_after_job"), Mapping) else {}
    before = job.get("models_before_job") if isinstance(job.get("models_before_job"), Mapping) else {}

    def flagged(name):
        value = job.get(name) if isinstance(job.get(name), Mapping) else (job_result or {}).get(name)
        if isinstance(value, Mapping):
            return value.get("value"), [str(r) for r in value.get("reasons") or []]
        return None, []

    failure, failure_reasons = flagged("infrastructure_failure")
    suspect, suspect_reasons = flagged("infrastructure_suspect")
    return {
        "job_dir": str(job_dir), "job_id": job.get("job_id") or (protocol or {}).get("job_id"),
        "job_json_present": bool(job), "protocol_present": protocol is not None,
        "session": job.get("session"), "status": job.get("status"), "exit_code": job.get("exit_code"),
        "watchdog": job.get("watchdog"),
        "models_before_job_all_ready": before.get("all_ready"),
        "models_after_job_all_ready": after.get("all_ready"),
        "models_after_job_missing": list(after.get("missing") or []),
        "infrastructure_failure": failure, "infrastructure_failure_reasons": failure_reasons,
        "infrastructure_suspect": suspect, "infrastructure_suspect_reasons": suspect_reasons,
        "job_result_present": job_result is not None,
        "runner_status": (job_result or {}).get("runner_status"),
        "interrupted_marker": (job_dir / "interrupted.json").is_file(),
    }, protocol


def _block_meta(job: Mapping[str, Any] | None, job_protocol: Mapping[str, Any] | None,
                registration: Any, assignment: Mapping[str, Any], clock_seconds: float | None,
                job_dir: Path | None) -> dict[str, Any]:
    reg_protocol = registration.get("protocol") if isinstance(registration, Mapping) else None
    sources = [("protocol.json", job_protocol), ("registration.protocol", reg_protocol)]

    def pick(key, check):
        for name, data in sources:
            if isinstance(data, Mapping) and check(data.get(key)):
                return data[key], name
        return None, None

    is_text = lambda v: isinstance(v, str) and bool(v.strip())  # noqa: E731
    task, task_source = pick("task", is_text)
    repeat, repeat_source = pick("repeat", lambda v: type(v) is int)
    fill, fill_source = pick("optional_fill", lambda v: isinstance(v, bool))
    condition, condition_source = pick("condition", is_text)
    job_id, _ = pick("job_id", is_text)
    limit, limit_source = pick("agent_seconds", lambda v: _number(v) is not None)
    limit = _number(limit)
    if limit is None and clock_seconds is not None:
        limit, limit_source = clock_seconds, "agent-clock.json"
    primary = None
    for _, data in sources:
        analysis = data.get("analysis") if isinstance(data, Mapping) else None
        if isinstance(analysis, Mapping) and isinstance(analysis.get("primary_repeats"), list):
            primary = [r for r in analysis["primary_repeats"] if type(r) is int]
            break
    job_id = job_id or (job or {}).get("job_id")
    if job_id is None and job_dir is not None and _JOB_ID.match(job_dir.name):
        job_id = job_dir.name
    match = _JOB_ID.match(job_id or "")
    if match:
        if repeat is None:
            repeat, repeat_source = int(match.group(1)), "job_id"
        if task is None:
            rest = match.group(2)
            known = condition or assignment.get("condition")
            if isinstance(known, str) and rest.endswith("-" + known):
                task, task_source = rest[: -len(known) - 1], "job_id"
    if fill is None and repeat is not None and primary:
        fill, fill_source = repeat not in primary, "analysis.primary_repeats"
    return {"task": task, "task_source": task_source, "repeat": repeat, "repeat_source": repeat_source,
            "optional_fill": fill, "optional_fill_source": fill_source,
            "required": (not fill) if fill is not None else None,
            "required_basis": fill_source if fill is not None else "unknown",
            "primary_repeats": primary, "job_id": job_id,
            "protocol_condition": condition, "protocol_condition_source":
                ("protocol.condition" if condition_source else None),
            "agent_seconds_limit": limit, "agent_seconds_limit_source": limit_source,
            "session": (job or {}).get("session")}


def _infrastructure(result: Mapping[str, Any] | None, job: Mapping[str, Any] | None, run_dir: Path | None,
                    trace_main, trace_consults, receipt_requests, model_calls) -> dict[str, Any]:
    """Preregistered infrastructure_error / infrastructure_suspect flags (both excluded from primary)."""
    errors, suspects = [], []
    status = (result or {}).get("agent_status")
    verifier = (result or {}).get("official_verifier") if isinstance((result or {}).get("official_verifier"),
                                                                     Mapping) else {}
    if status == "infrastructure_error":
        errors.append("agent_status_infrastructure_error")
    if result is not None and verifier.get("status") in ("infrastructure_error", "unscored"):
        errors.append(f"official_verifier_{verifier.get('status')}")
    if job and job.get("job_json_present"):
        if job.get("infrastructure_failure"):
            errors.extend(f"job:{r}" for r in job["infrastructure_failure_reasons"] or ["infrastructure_failure"])
        if type(job.get("exit_code")) is int and job["exit_code"] != 0:
            errors.append("runner_exit_code_nonzero")
        if job.get("status") in ("finished", "watchdog_terminated") and run_dir is not None \
                and not (run_dir / "summary.json").is_file():
            errors.append("trial_summary_missing")
        if job.get("infrastructure_suspect"):
            suspects.extend(f"job:{r}" for r in job["infrastructure_suspect_reasons"] or ["infrastructure_suspect"])
        if job.get("models_after_job_all_ready") is False:
            suspects.append("post_job_endpoint_probe_failed")
    for record in trace_main or []:
        code = record.get("executor_status_code")
        if type(code) is int and code >= 500:
            suspects.append("D12_executor_http_5xx")
    for row in receipt_requests or []:
        if isinstance(row, Mapping) and row.get("status") == "error" and row.get("error_type") in TRANSPORT_ERRORS:
            suspects.append(f"D12_request_transport:{row['error_type']}")
    for consult in trace_consults or []:
        detail = consult["detail"]
        proposal = detail.get("proposal") if isinstance(detail.get("proposal"), Mapping) else {}
        if type(proposal.get("status_code")) is int and proposal["status_code"] >= 500:
            suspects.append("D12_memo_http_5xx")
        if detail.get("error_type") in TRANSPORT_ERRORS:
            suspects.append(f"D12_memo_transport:{detail['error_type']}")
        for candidate in detail.get("candidates") or []:
            if (isinstance(candidate, Mapping) and str(candidate.get("actor")) in INFRA_ACTORS
                    and candidate.get("error_type") in TRANSPORT_ERRORS):
                suspects.append(f"{candidate['actor']}_transport:{candidate['error_type']}")
    for call in model_calls or []:
        if not isinstance(call, Mapping) or str(call.get("actor")) not in INFRA_ACTORS:
            continue
        if type(call.get("http_status")) is int and call["http_status"] >= 500:
            suspects.append(f"{call['actor']}_http_5xx")
        if call.get("actor") == "D12" and call.get("purpose") == "executor" and call.get("status") == "error":
            suspects.append("D12_executor_call_error")
    errors, suspects = sorted(set(errors)), sorted(set(suspects))
    return {"infrastructure_error": bool(errors), "error_reasons": errors,
            "infrastructure_suspect": bool(suspects), "suspect_reasons": suspects,
            "excluded_from_primary": bool(errors or suspects),
            "rule": ("infrastructure_error: agent/official verifier infrastructure_error or unscored, runner exit "
                     "!= 0, job infrastructure_failure, missing trial summary; infrastructure_suspect: failed "
                     "post-job endpoint probe, D12/D16/D9 transport error or HTTP 5xx (expert budget timeouts "
                     "are not infrastructure)")}


# ---------------------------------------------------------------------------
# Consults: mapping, windows, linkage
# ---------------------------------------------------------------------------

def _trace_consults(rows: list[Any] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Main per-request trace records and the proposal_review consults they carry."""
    main = [r for r in rows or [] if isinstance(r, Mapping) and "executor_status_code" in r]
    consults = []
    for position, record in enumerate(main):
        collective = record.get("collective") if isinstance(record.get("collective"), Mapping) else None
        analyst = record.get("analyst") if isinstance(record.get("analyst"), Mapping) else {}
        review = analyst.get("review") if isinstance(analyst.get("review"), Mapping) else None
        for detail, trigger in ((collective, (collective or {}).get("trigger")), (review, "auto")):
            if isinstance(detail, Mapping) and detail.get("strategy") == "proposal_review":
                consults.append({"trace_position": position, "trigger": trigger, "detail": detail})
    return main, consults


def _annotation_label(annotation: Any) -> str:
    if annotation is None:
        return "unannotated"
    if isinstance(annotation, Mapping):
        if type(annotation.get("point_index")) is int:
            view = annotation.get("context_view")
            return f"point_{annotation['point_index']}" + (f":{view}" if isinstance(view, str) else "")
        for key in ("label", "trigger", "name", "id"):
            if isinstance(annotation.get(key), str):
                return annotation[key]
    return "annotation_" + _digest(annotation)[:8]


def _trigger_class(annotation: Any, requested_mode: Any) -> str:
    """forced_point (controller point / legacy 'always' target), initial_panel, auto (Soft16 etc.)."""
    if isinstance(annotation, Mapping) and type(annotation.get("point_index")) is int:
        return "forced_point"
    if requested_mode == "always":
        return "forced_point"
    if requested_mode in ("initial_panel", "auto"):
        return str(requested_mode)
    return str(requested_mode) if requested_mode is not None else "unknown"


def _status_class(status: Any) -> str:
    return status if status in EXPERT_STATUSES else "other"


def _linkage(output: str, tokens: dict[str, set[str]], marker: str | None, window: list[dict[str, Any]],
             packet: _Corpus | None, memo: _Corpus | None, history: _Corpus | None, k: int,
             unavailable: str | None, window_info: Mapping[str, Any] | None = None) -> dict[str, Any]:
    window_info = window_info or {}
    result: dict[str, Any] = {
        "method": "lexical_observational", "k": k, "compared_call_count": len(window),
        "window_end_request_index": window_info.get("end_request_index"),
        "window_cut_at_next_consult": window_info.get("cut"),
        "expert_token_counts": {kind: len(tokens[kind]) for kind in TOKEN_KINDS},
        "overlap": [], "overlap_tokens": [], "decisive_overlap_tokens": [], "novel_to_trajectory_tokens": [],
        "label": None, "label_unavailable_reason": None,
        "novelty_basis": "d12_request_history_at_consult+d12_memo",
        "packet_relative": {"label": None, "novel_to_packet_tokens": [], "comparable_across_views": False},
    }
    if marker is not None:
        result["label"] = "no_op"
        return result
    if not output.strip():
        result["label_unavailable_reason"] = "no_output"
        return result
    if unavailable:
        result["label_unavailable_reason"] = unavailable
        return result
    if not window:
        result["label_unavailable_reason"] = "no_subsequent_d12_tool_calls"
        return result
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for item in window:
        ctok = item["_tokens"]
        for kind in TOKEN_KINDS:
            if kind == "path":
                pairs = [(e, c) for e in tokens["path"] for c in ctok["path"] if _paths_match(e, c)]
            else:
                pairs = [(e, e) for e in tokens[kind] & ctok[kind]]
            for expert_token, call_token in pairs:
                slot = found.setdefault((kind, expert_token), {"matched_call_tokens": set(), "call_offsets": set()})
                slot["matched_call_tokens"].add(call_token)
                slot["call_offsets"].add(item["offset"])
    overlap = []
    for (kind, token), slot in sorted(found.items()):
        overlap.append({"kind": kind, "token": token, "decisive": decisive_token(kind, token),
                        "matched_call_tokens": sorted(slot["matched_call_tokens"])[:5],
                        "call_offsets": sorted(slot["call_offsets"]),
                        "in_d12_request_history": history.has(kind, token) if history is not None else None,
                        "in_d12_memo": memo.has(kind, token) if memo is not None else None,
                        "in_given_packet": packet.has(kind, token) if packet is not None else None})
    result["overlap"] = overlap
    result["overlap_tokens"] = [o["token"] for o in overlap]
    decisive = [o for o in overlap if o["decisive"]]
    result["decisive_overlap_tokens"] = [o["token"] for o in decisive]
    if not overlap:
        result["label"] = "no_overlap"
        return result
    if packet is not None and decisive:
        novel_packet = [o["token"] for o in decisive if o["in_given_packet"] is False]
        result["packet_relative"].update(label="novel_to_packet" if novel_packet else "in_packet",
                                         novel_to_packet_tokens=novel_packet)
    if not decisive:
        result["label"] = "generic_overlap_only"
        return result
    if history is None:
        result["label_unavailable_reason"] = "d12_request_history_unavailable"
        return result
    novel = [o for o in decisive if o["in_d12_request_history"] is False and o["in_d12_memo"] is not True]
    result["novel_to_trajectory_tokens"] = [o["token"] for o in novel]
    result["label"] = "novel_to_trajectory" if novel else "overlap_in_trajectory"
    return result


def _window(d12_calls: Sequence[Mapping[str, Any]], request_index: int | None, raw_count: int | None, k: int,
            end_request: int | None = None, end_raw: int | None = None):
    """D12's next K native calls after a consult, cut at the next consult; None when unknown."""
    if d12_calls and d12_calls[0].get("request_index") is None and "history_position" in d12_calls[0]:
        if raw_count is None:
            return None, None  # history-only layout: calls after the consult's message count
        pool = [c for c in d12_calls if c["history_position"] >= raw_count]
        kept = [c for c in pool if end_raw is None or c["history_position"] < end_raw]
    else:
        if request_index is None:
            return None, None
        pool = [c for c in d12_calls if c.get("request_index") is not None and c["request_index"] >= request_index]
        kept = [c for c in pool if end_request is None or c["request_index"] < end_request]
    return kept[:k], len(kept) < k and len(pool) > len(kept)


def _delivered_opinions(guidance: Any) -> dict[str, list[str]] | None:
    """actor -> opinions actually placed in D12's guidance JSON; None if unparsable."""
    if not isinstance(guidance, str):
        return None
    if not guidance.strip():
        return {}
    try:
        payload = json.loads(guidance.rsplit("\n", 1)[-1])
    except ValueError:
        return None
    reviews = payload.get("reviews") if isinstance(payload, Mapping) else None
    if not isinstance(reviews, list):
        return None
    delivered: dict[str, list[str]] = {}
    for review in reviews:
        if isinstance(review, Mapping) and isinstance(review.get("opinion"), str):
            delivered.setdefault(str(review.get("actor")), []).append(review["opinion"])
    return delivered


def _decode_packet(expert: Mapping[str, Any]) -> tuple[Any, int | None]:
    messages = expert.get("input_messages")
    if not isinstance(messages, list) or len(messages) < 2 or not isinstance(messages[1], Mapping):
        return None, None
    content = messages[1].get("content")
    if not isinstance(content, str):
        return None, None
    try:
        return json.loads(content), len(content)
    except ValueError:
        return content, len(content)


def _expert_refs(actor: str, record: Mapping[str, Any], index: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    view_private = record.get("view_private") if isinstance(record.get("view_private"), Mapping) else None
    actors = (view_private or {}).get("actors") if isinstance((view_private or {}).get("actors"), Mapping) else {}
    meta = actors.get(actor) if isinstance(actors.get(actor), Mapping) else None
    if meta is not None:
        raw = [r for r in meta.get("raw_refs") or [] if isinstance(r, str)]
        summarized = [r for r in meta.get("summarized_refs") or [] if isinstance(r, str)]
        counts = {"source": "view_private", "raw": len(raw), "summarized": len(summarized),
                  "omitted": len(meta.get("omitted_refs") or []),
                  "truncated": len(meta.get("truncated_refs") or [])}
        return counts, [(r, "raw") for r in raw] + [(r, "summarized") for r in summarized]
    context = record.get("expert_context") if isinstance(record.get("expert_context"), Mapping) else {}
    public = (context.get("actors") or {}).get(actor) if isinstance(context.get("actors"), Mapping) else None
    given = [(ref, slot["given_as"]) for ref, slot in index.items()]
    if isinstance(public, Mapping):
        counts = {"source": "public_summary", "raw": _count(public.get("raw_ref_count")),
                  "summarized": _count(public.get("summarized_ref_count")),
                  "omitted": _count(public.get("omitted_ref_count")),
                  "truncated": _count(public.get("truncated_ref_count"))}
    elif index:
        counts = {"source": "packet_scan", "raw": sum(g == "raw" for _, g in given),
                  "summarized": sum(g == "summarized" for _, g in given), "omitted": None, "truncated": None}
    else:
        counts = {"source": None, "raw": None, "summarized": None, "omitted": None, "truncated": None}
    return counts, given


def _ordinal(request_index: int | None, annotation: Any, arrivals: Mapping[int, Mapping[str, Any]]) -> int | None:
    ordinal = (arrivals.get(request_index) or {}).get("task_request_index") if request_index is not None else None
    if type(ordinal) is not int and isinstance(annotation, Mapping) and type(annotation.get("task_request_index")) is int:
        ordinal = annotation["task_request_index"]
    return ordinal if type(ordinal) is int else None


def _consult(record, request_index, method, d12_calls, k, history_corpus, arrivals,
             end_request=None, end_raw=None) -> dict[str, Any]:
    context = record.get("expert_context") if isinstance(record.get("expert_context"), Mapping) else {}
    view_private = record.get("view_private") if isinstance(record.get("view_private"), Mapping) else {}
    memo = record.get("memo") if isinstance(record.get("memo"), Mapping) else {}
    memo_text = memo.get("text") if isinstance(memo.get("text"), str) else None
    delivered_opinions = _delivered_opinions(record.get("guidance"))
    raw_count = _count(record.get("raw_message_count"))
    later, cut = _window(d12_calls, request_index, raw_count, k, end_request, end_raw)
    unavailable = "consult_request_unmapped" if later is None else None
    window_items = [{**item, "offset": offset, "_tokens": call_tokens(item["_call"])}
                    for offset, item in enumerate(later or [], 1)]
    window_info = {"end_request_index": end_request, "cut": cut}
    memo_corpus = _Corpus(memo_text) if memo_text is not None else None
    history = history_corpus(request_index)
    annotation = record.get("annotation")
    experts = []
    for expert in record.get("experts") or []:
        if not isinstance(expert, Mapping):
            continue
        actor = str(expert.get("actor"))
        output = expert.get("output") if isinstance(expert.get("output"), str) else ""
        status = expert.get("status")
        packet, packet_chars = _decode_packet(expert)
        corpus = _Corpus(packet) if packet is not None else None
        index = packet_index(packet)
        refs, given = _expert_refs(actor, record, index)
        if packet_chars is None and isinstance((context.get("actors") or {}).get(actor), Mapping):
            packet_chars = _count(context["actors"][actor].get("packet_chars"))
        marker = no_op_marker(output)
        tokens = expert_tokens(output)
        if delivered_opinions is not None:
            delivered = bool(output.strip()) and output in delivered_opinions.get(actor, [])
            delivery_basis = "guidance_reviews"
        else:
            delivered = status == "ok" and bool(output.strip())
            delivery_basis = "status_rule"
        has_output = bool(output.strip())
        packet_mode = context.get("mode") if actor in CANDIDATE_ACTORS else "review_packet"
        uses = [_ref_use(ref, given_as, index.get(ref), output, tokens) for ref, given_as in given] if has_output else []
        by_given: dict[str, dict[str, int]] = {}
        for use in uses:
            slot = by_given.setdefault(use["given_as"], {"given": 0, "used": 0})
            slot["given"] += 1
            slot["used"] += int(use["used_lexical"])
        usage = expert.get("usage")
        cached, cached_source = _cached_tokens(usage, expert)
        linkage = _linkage(output, tokens, marker, window_items, corpus, memo_corpus, history, k, unavailable,
                           window_info)
        linkage["packet_relative"]["view_mode"] = packet_mode
        experts.append({
            "actor": actor, "role": expert.get("role"), "model": expert.get("model"),
            "status": status, "status_class": _status_class(status),
            "finish_reason": expert.get("finish_reason"), "error_type": expert.get("error_type"),
            "elapsed_seconds": _number(expert.get("elapsed_seconds")),
            "request_count": _count(expert.get("request_count")),
            "usage": _usage(usage), "cached_tokens": cached, "cached_tokens_source": cached_source,
            "delivered_to_d12": delivered, "delivery_basis": delivery_basis,
            "output_chars": len(output), "no_op": marker is not None, "no_op_marker": marker,
            "packet_mode": packet_mode,
            "view_version": (context.get("view_version", view_private.get("view_version"))
                             if actor in CANDIDATE_ACTORS else None),
            "packet_chars": packet_chars, "refs": refs,
            "linkage": linkage,
            "given_ref_use": {
                "method": "lexical_observational", "view_mode": packet_mode, "comparable_across_views": False,
                "given_ref_count": len(given) if has_output else None,
                "resolved_ref_count": sum(u["resolved_in_packet"] for u in uses) if has_output else None,
                "used_ref_count": sum(u["used_lexical"] for u in uses) if has_output else None,
                "by_given_as": {key: by_given[key] for key in sorted(by_given)},
                "refs": uses,
            },
        })
    requested = record.get("requested_mode")
    return {
        "captured": True, "consult_sequence": record.get("consult_sequence"),
        "recorded_at": record.get("recorded_at"), "schema_version": record.get("schema_version"),
        "trigger": requested, "trigger_class": _trigger_class(annotation, requested),
        "annotation": annotation, "annotation_label": _annotation_label(annotation),
        "status": record.get("status"), "error_type": record.get("error_type"),
        "elapsed_seconds": _number(record.get("elapsed_seconds")),
        "view": {"mode": context.get("mode"), "requested_mode": context.get("requested_mode"),
                 "assignment_source": context.get("assignment_source"),
                 "fallback_error": context.get("fallback_error"),
                 "view_version": context.get("view_version", view_private.get("view_version")),
                 "shard_version": context.get("shard_version", view_private.get("shard_version"))},
        "request_index": request_index, "request_mapping": method,
        "task_request_index": _ordinal(request_index, annotation, arrivals),
        "raw_message_count": raw_count,
        "memo": {"elapsed_seconds": _number(memo.get("elapsed_seconds")),
                 "content_chars": _count(memo.get("content_chars")),
                 "status_code": memo.get("status_code"), "finish_reason": memo.get("finish_reason"),
                 "usage": _usage(memo.get("usage"))},
        "next_d12_tool_calls": [{"offset": w["offset"], "request_index": w["request_index"],
                                 "tool_name": w["tool_name"], "action_classes": w["action_classes"],
                                 "strict_write": w["strict_write"], "executed": w["executed"]}
                                for w in window_items],
        "experts": experts,
    }


def _trace_consult_detail(consult: Mapping[str, Any], request_index: int | None,
                          arrivals: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """A consult known only from the gateway trace (no captured expert outputs)."""
    detail = consult["detail"]
    context = detail.get("expert_context") if isinstance(detail.get("expert_context"), Mapping) else {}
    proposal = detail.get("proposal") if isinstance(detail.get("proposal"), Mapping) else {}
    mode = (arrivals.get(request_index) or {}).get("execution_mode") if request_index is not None else None
    trigger = mode or consult.get("trigger")
    actors_ctx = context.get("actors") if isinstance(context.get("actors"), Mapping) else {}
    experts = []
    for candidate in detail.get("candidates") or []:
        if not isinstance(candidate, Mapping):
            continue
        actor = str(candidate.get("actor"))
        public = actors_ctx.get(actor) if isinstance(actors_ctx.get(actor), Mapping) else None
        cached, cached_source = _cached_tokens(candidate.get("usage"), candidate)
        experts.append({
            "actor": actor, "role": candidate.get("role"), "model": candidate.get("model"),
            "status": candidate.get("status"), "status_class": _status_class(candidate.get("status")),
            "finish_reason": candidate.get("finish_reason"), "error_type": candidate.get("error_type"),
            "elapsed_seconds": _number(candidate.get("elapsed_seconds")),
            "request_count": _count(candidate.get("request_count")),
            "usage": _usage(candidate.get("usage")), "cached_tokens": cached, "cached_tokens_source": cached_source,
            "delivered_to_d12": None, "delivery_basis": None,
            "output_chars": _count(candidate.get("content_chars")), "no_op": None, "no_op_marker": None,
            "packet_mode": context.get("mode") if actor in CANDIDATE_ACTORS else "review_packet",
            "view_version": context.get("view_version") if actor in CANDIDATE_ACTORS else None,
            "packet_chars": _count(public.get("packet_chars")) if public else None,
            "refs": ({"source": "public_summary", "raw": _count(public.get("raw_ref_count")),
                      "summarized": _count(public.get("summarized_ref_count")),
                      "omitted": _count(public.get("omitted_ref_count")),
                      "truncated": _count(public.get("truncated_ref_count"))} if public else None),
            "linkage": None, "given_ref_use": None,
        })
    return {
        "captured": False, "consult_sequence": None, "recorded_at": None, "schema_version": None,
        "trigger": trigger, "trigger_class": _trigger_class(None, trigger), "annotation": None,
        "annotation_label": "unannotated", "status": detail.get("status"), "error_type": detail.get("error_type"),
        "elapsed_seconds": _number(detail.get("elapsed_seconds")),
        "view": {"mode": context.get("mode"), "requested_mode": context.get("requested_mode"),
                 "assignment_source": context.get("assignment_source"),
                 "fallback_error": context.get("fallback_error"),
                 "view_version": context.get("view_version"), "shard_version": context.get("shard_version")},
        "request_index": request_index, "request_mapping": "gateway_trace_order" if request_index is not None else None,
        "task_request_index": _ordinal(request_index, None, arrivals), "raw_message_count": None,
        "memo": {"elapsed_seconds": _number(proposal.get("elapsed_seconds")),
                 "content_chars": _count(proposal.get("content_chars")),
                 "status_code": proposal.get("status_code"), "finish_reason": proposal.get("finish_reason"),
                 "usage": _usage(proposal.get("usage"))},
        "next_d12_tool_calls": [], "experts": experts,
    }


# ---------------------------------------------------------------------------
# Per-attempt analysis
# ---------------------------------------------------------------------------

def analyze_attempt(attempt_dir: str | Path, *, k: int = DEFAULT_K, run_dir: Path | None = None,
                    stop: Path | None = None) -> dict[str, Any]:
    """Descriptive per-attempt analysis; tolerant of every missing input."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    attempt = Path(attempt_dir)
    service = attempt / "service"
    control = service / "control"
    result = _mapping(_read_json(attempt / "result.json"))
    assignment = (result or {}).get("assignment")
    if not isinstance(assignment, Mapping):
        assignment = _mapping(_read_json(attempt / "assignment.json")) or {}
    run_dir = run_dir if run_dir is not None else _find_run_dir(attempt, stop)
    job_dir = _find_job_dir(attempt, stop)
    job, job_protocol = _job_metadata(job_dir)
    files = _control_files(control)
    receipt_rows, receipt_malformed = _read_jsonl(control / "controller-receipts.jsonl")
    receipt = next((r for r in reversed(receipt_rows or []) if isinstance(r, Mapping)), None)
    trace_rows, trace_malformed = _read_jsonl(service / "gateway.jsonl")
    expert_rows, expert_malformed = _read_jsonl(service / "expert-io.jsonl")
    registration = _read_json(run_dir / "registration.json") if run_dir is not None else None

    # --- timing ---------------------------------------------------------------
    clock = _read_json(attempt / "agent-clock.json")
    clock_seconds = _number((clock or {}).get("agent_seconds")) if isinstance(clock, Mapping) else None
    block = _block_meta(job, job_protocol, registration, assignment, clock_seconds, job_dir)
    agent_seconds = clock_seconds
    if agent_seconds is None and isinstance(registration, Mapping):
        agent_seconds = _number((registration.get("protocol") or {}).get("agent_seconds"))
    if agent_seconds is None:
        agent_seconds = block["agent_seconds_limit"]
    wall = _number((result or {}).get("agent_wall_seconds"))
    arrivals: dict[int, Mapping[str, Any]] = {}
    for row in (receipt or {}).get("requests") or []:
        if isinstance(row, Mapping) and type(row.get("arrival_index")) is int:
            arrivals[row["arrival_index"]] = row

    def elapsed_at_arrival(index: int | None) -> float | None:
        remaining = _number((arrivals.get(index) or {}).get("remaining_agent_seconds_at_arrival"))
        if agent_seconds is None or remaining is None:
            return None
        return round(agent_seconds - remaining, 6)

    def share(seconds: float | None) -> float | None:
        return round(seconds / wall, 6) if seconds is not None and wall else None

    # --- request histories: message counts and the union Evidence Ledger --------
    request_indices = sorted(set(files["request"]) | set(files["effective-request"]))
    message_counts: dict[int, int] = {}
    tool_requests: dict[int, bool] = {}
    union: dict[str, Any] = {}
    result_seen_at: dict[str, int] = {}
    for index in request_indices:
        body = _read_json(files["effective-request"].get(index) or files["request"][index])
        messages = body.get("messages") if isinstance(body, Mapping) else None
        if not isinstance(messages, list):
            continue
        message_counts[index] = len(messages)
        tool_requests[index] = bool(body.get("tools"))
        clean = [m for m in messages if isinstance(m, Mapping)]
        for unit in build_ledger(clean, clean).exchanges:
            if unit.ref not in union:
                union[unit.ref] = unit
                result_seen_at[unit.ref] = index
    exchanges = list(union.values())
    by_tool_results: dict[str, dict[str, int]] = {}
    for unit in exchanges:
        slot = by_tool_results.setdefault(str(unit.tool_name), {"results": 0, "error_signal": 0})
        slot["results"] += 1
        slot["error_signal"] += int(unit.error_signal)

    # --- D12 public responses ----------------------------------------------------
    d12_calls: list[dict[str, Any]] = []

    def add_call(call, **where):
        unit = _call_unit(call)
        name, canonical = _signature(call)
        call_id = call.get("id") if isinstance(call.get("id"), str) else None
        strict = call_write_class(call)
        d12_calls.append({**where, "tool_name": name,
                          "action_classes": sorted(unit.action_classes) if unit else [],
                          "strict_write": strict["write"], "unclassified_execution": strict["unclassified"],
                          "executed": (f"tool:{call_id}" in union) if call_id else None,
                          "_canonical": canonical, "_call": call})

    response_indices = sorted(files["response"])
    text_only_responses = 0
    for turn, index in enumerate(response_indices, 1):
        payload = _read_json(files["response"][index])
        choices = payload.get("choices") if isinstance(payload, Mapping) else None
        message = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], Mapping) else None
        calls = (message or {}).get("tool_calls") if isinstance(message, Mapping) else None
        calls = [c for c in calls or [] if isinstance(c, Mapping)]
        if not calls:
            text_only_responses += 1
        for call in calls:
            add_call(call, request_index=index, d12_turn_index=turn)
    history_source = "response_files"
    if not response_indices and request_indices:
        # Older layouts without saved responses: recover D12 calls from the last history.
        history_source = "final_request_history"
        last = _read_json(files["effective-request"].get(request_indices[-1]) or files["request"][request_indices[-1]])
        messages = last.get("messages") if isinstance(last, Mapping) else []
        turn = 0
        for position, message in enumerate(messages or []):
            if isinstance(message, Mapping) and message.get("role") == "assistant":
                turn += 1
                for call in message.get("tool_calls") or []:
                    if isinstance(call, Mapping):
                        add_call(call, request_index=None, history_position=position, d12_turn_index=turn)
    for ordinal, item in enumerate(d12_calls, 1):
        item["tool_call_ordinal"] = ordinal

    # --- trace association (per-request wall time) -----------------------------
    trace_main, trace_consult_rows = _trace_consults(trace_rows)
    effective_order = sorted(files["effective-request"])
    associated = bool(trace_main) and len(trace_main) == len(effective_order)
    trace_request_index = {pos: effective_order[pos] for pos in range(len(trace_main))} if associated else {}
    request_wall = {trace_request_index[pos]: _number(rec.get("elapsed_seconds"))
                    for pos, rec in enumerate(trace_main)} if associated else {}

    # --- first modification (strict analysis-own classifier; a heuristic) -------
    first_modify = None
    unclassified_before: Counter[str] = Counter()
    for item in d12_calls:
        if item["executed"] is False:
            continue  # issued but never executed: not a modification
        if item["strict_write"]:
            arrival = elapsed_at_arrival(item["request_index"])
            wall_seconds = request_wall.get(item["request_index"])
            response = round(arrival + wall_seconds, 6) if arrival is not None and wall_seconds is not None else None
            first_modify = {
                "method": WRITE_CLASSIFIER_VERSION, "heuristic": True, "write_reason": item["strict_write"],
                "tool_name": item["tool_name"], "tool_call_ordinal": item["tool_call_ordinal"],
                "d12_turn_index": item["d12_turn_index"], "request_index": item["request_index"],
                "task_request_index": (arrivals.get(item["request_index"]) or {}).get("task_request_index"),
                "elapsed_seconds_at_request_arrival": arrival,
                "elapsed_share_at_request_arrival": share(arrival),
                "elapsed_seconds_at_response": response, "elapsed_share_at_response": share(response),
                "share_denominator": "agent_wall_seconds",
                "earlier_calls_with_unclassified_execution": sum(unclassified_before.values()),
                "earlier_unclassified_by_reason": _sorted_counts(unclassified_before),
            }
            break
        if item["unclassified_execution"]:
            unclassified_before[item["unclassified_execution"]] += 1

    # --- consults: map captured records, then add uncaptured trace consults -------
    point_arrival: dict[int, int] = {}
    consult_points = (receipt or {}).get("consult_points")
    if isinstance(consult_points, list):
        for point in consult_points:
            if (isinstance(point, Mapping) and type(point.get("point_index")) is int
                    and type(point.get("arrival_index")) is int):
                point_arrival[point["point_index"]] = point["arrival_index"]
    task_ordinal_arrival: dict[int, int] = {}
    for index in sorted(arrivals):
        row = arrivals[index]
        if type(row.get("task_request_index")) is int and not row.get("retry_of_previous_task_request"):
            task_ordinal_arrival.setdefault(row["task_request_index"], index)

    records = [r for r in expert_rows or [] if isinstance(r, Mapping)]
    records.sort(key=lambda r: (r.get("consult_sequence") if type(r.get("consult_sequence")) is int else 1 << 30))
    history_cache: dict[int, _Corpus | None] = {}

    def history_corpus(index: int | None) -> _Corpus | None:
        """D12's request history at a consult: effective request plus original request (if different)."""
        if index is None:
            return None
        if index not in history_cache:
            histories = []
            for kind in ("effective-request", "request"):
                body = _read_json(files[kind].get(index))
                if isinstance(body, Mapping) and isinstance(body.get("messages"), list):
                    if not histories or body["messages"] != histories[0]:
                        histories.append(body["messages"])
            history_cache[index] = _Corpus(histories) if histories else None
        return history_cache[index]

    trace_consult_requests = [trace_request_index.get(c["trace_position"]) for c in trace_consult_rows]
    mapped_records: list[tuple[Mapping[str, Any], int | None, str | None]] = []
    previous_index: int | None = None
    for position, record in enumerate(records):
        annotation = record.get("annotation")
        mapped, method = None, None
        if isinstance(annotation, Mapping):
            if type(annotation.get("arrival_index")) is int:
                mapped, method = annotation["arrival_index"], "annotation.arrival_index"
            elif type(annotation.get("point_index")) is int and annotation["point_index"] in point_arrival:
                mapped, method = point_arrival[annotation["point_index"]], "receipt.consult_points"
            elif type(annotation.get("task_request_index")) is int and annotation["task_request_index"] in task_ordinal_arrival:
                mapped, method = task_ordinal_arrival[annotation["task_request_index"]], "receipt.task_request_index"
        count = record.get("raw_message_count")
        if mapped is None and type(count) is int:
            later = [i for i in sorted(message_counts) if message_counts[i] == count
                     and (previous_index is None or i > previous_index)]
            same = [i for i in sorted(message_counts) if message_counts[i] == count and i == previous_index]
            if later or same:
                mapped, method = (later or same)[0], "raw_message_count"
        if (mapped is None and associated and len(trace_consult_requests) == len(records)
                and trace_consult_requests[position] is not None):
            mapped, method = trace_consult_requests[position], "gateway_trace_order"
        if mapped is not None:
            previous_index = mapped
        mapped_records.append((record, mapped, method))

    captured_requests = {m for _, m, _ in mapped_records if m is not None}
    capture_incomplete = (expert_rows is not None and trace_rows is not None
                          and len(trace_consult_rows) > len(records))
    uncaptured: list[tuple[dict[str, Any], int | None]] = []
    unplaced = 0
    if expert_rows is None:
        uncaptured = list(zip(trace_consult_rows, trace_consult_requests))
    elif capture_incomplete:
        missing = len(trace_consult_rows) - len(records)
        candidates = [(c, r) for c, r in zip(trace_consult_rows, trace_consult_requests)
                      if r is not None and r not in captured_requests]
        if associated and len(candidates) == missing:
            uncaptured = candidates
        else:
            unplaced = missing
    boundaries = sorted(captured_requests | {r for _, r in uncaptured if r is not None})
    raw_boundaries = sorted({_count(r.get("raw_message_count")) for r, _, _ in mapped_records} - {None})
    consults: list[dict[str, Any]] = []
    for record, mapped, method in mapped_records:
        raw_count = _count(record.get("raw_message_count"))
        end_request = next((b for b in boundaries if mapped is not None and b > mapped), None)
        end_raw = next((b for b in raw_boundaries if raw_count is not None and b > raw_count), None)
        consults.append(_consult(record, mapped, method, d12_calls, k, history_corpus, arrivals,
                                 end_request, end_raw))
    consults.extend(_trace_consult_detail(c, r, arrivals) for c, r in uncaptured)
    consults.sort(key=lambda c: (c["request_index"] is None, c["request_index"] or 0,
                                 c["consult_sequence"] if type(c["consult_sequence"]) is int else 1 << 30))
    # Gateway stall reason of the request that carried each consult, so Soft16
    # (soft_stall_long_tool_loop) can be separated from structural-stall consults.
    stall_by_request = {trace_request_index[pos]: rec.get("stall_reason")
                        for pos, rec in enumerate(trace_main)} if associated else {}
    for consult in consults:
        reason = stall_by_request.get(consult["request_index"]) if consult["request_index"] is not None else None
        consult["stall_reason"] = reason if isinstance(reason, str) and len(reason) <= 80 else None
        consult["auto_subclass"] = (None if consult["trigger_class"] != "auto" else
                                    "soft16" if consult["stall_reason"] == "soft_stall_long_tool_loop" else
                                    "structural_or_other" if consult["stall_reason"] else "unknown")

    consult_summary = _consult_summary(
        consults, expert_present=expert_rows is not None, records_count=len(records),
        expert_malformed=expert_malformed, trace_present=trace_rows is not None,
        trace_count=len(trace_consult_rows), capture_incomplete=capture_incomplete, unplaced=unplaced)
    has_requests = bool(request_indices)
    has_calls = bool(response_indices) or has_requests
    repeats_issued = _repeat_summary([(c["tool_name"], c["_canonical"], c["request_index"]) for c in d12_calls]
                                     if has_calls else None)
    executed_items = []
    for unit in sorted(exchanges, key=lambda u: (result_seen_at.get(u.ref, 0), u.order)):
        name, canonical = _signature(unit.call) if unit.call else (unit.tool_name, "")
        executed_items.append((name, canonical, result_seen_at.get(unit.ref)))
    repeats_executed = _repeat_summary(executed_items if has_requests else None)
    receipt_summary = None
    if receipt is not None:
        receipt_summary = {
            "schema_version": receipt.get("schema_version"),
            "target_status": receipt.get("target_status"), "arrivals": _count(receipt.get("arrivals")),
            "external_task_requests": _count(receipt.get("external_task_requests")),
            "retry_arrivals": sum(bool(r.get("retry_of_previous_task_request")) for r in arrivals.values()),
            "errors": list(receipt.get("errors") or []),
            "consult_points_present": isinstance(consult_points, list),
            "consult_points": [{**{key: p.get(key) for key in ("point_index", "task_request_index", "action",
                                                            "context_view", "status", "attempted", "consumed",
                                                            "arrival_index")},
                                "reached": p.get("arrival_index") is not None,
                                "dispatch_actors": sorted({str(c.get("actor")) for c in p.get("dispatch") or []
                                                           if isinstance(c, Mapping)})}
                               for p in consult_points if isinstance(p, Mapping)] if isinstance(consult_points, list) else None,
            "malformed_lines": receipt_malformed,
        }
    tool_counts = Counter(str(c["tool_name"]) for c in d12_calls)
    model_tokens = _token_subtotals(attempt, result)
    resources = (result or {}).get("resources") if isinstance((result or {}).get("resources"), Mapping) else {}
    model_calls = resources.get("model_calls") if isinstance(resources.get("model_calls"), list) else None
    if model_calls is None:
        rows, _ = _read_jsonl(service / "observations.jsonl")
        model_calls = [c for r in rows or [] if isinstance(r, Mapping) and r.get("event_type") == "resource_cost"
                       and isinstance(r.get("data"), Mapping) for c in r["data"].get("model_calls") or []]
    infrastructure = _infrastructure(result, job, run_dir, trace_main, trace_consult_rows,
                                     (receipt or {}).get("requests"), model_calls)
    state = ("finished" if result is not None else "interrupted" if attempt.is_dir() else "not_created")
    for item in d12_calls:
        item.pop("_canonical", None)
        item.pop("_call", None)
    return {
        "schema_version": ATTEMPT_SCHEMA, "tool": tool_identity(),
        "analysis_kind": "descriptive_lexical_observational", "causal_claims": False,
        "contains_task_private_content": True, "method_note": METHOD_NOTE, "k": k,
        "attempt_dir": str(attempt), "run_dir": str(run_dir) if run_dir is not None else None,
        "attempt_state": state, "scored_state_note": ("no result.json: interrupted, unscored, outcomes null"
                                                      if state != "finished" else None),
        "inputs": {
            "result_json": result is not None, "expert_io": expert_rows is not None,
            "expert_io_malformed_lines": expert_malformed, "control_dir": control.is_dir(),
            "receipt": receipt is not None, "gateway_trace": trace_rows is not None,
            "gateway_trace_malformed_lines": trace_malformed,
            "observations": (service / "observations.jsonl").is_file(),
            "request_files": len(files["request"]), "effective_request_files": len(files["effective-request"]),
            "response_files": len(files["response"]),
            "gateway_trace_request_association": "positional" if associated else None,
            "d12_call_source": history_source if d12_calls or request_indices else None,
            "job_dir": job["job_dir"] if job else None,
        },
        "assignment": {key: assignment.get(key) for key in ("action", "condition", "run_id", "trial_id",
                                                           "attempt_id", "order_index", "assignment_id")},
        "job": job, "block": block,
        "model_identity": model_identity(attempt, run_dir, result),
        "run_domain": run_domain(result, registration, attempt),
        "infrastructure": infrastructure,
        "outcome": {"agent_status": (result or {}).get("agent_status"), "agent_wall_seconds": wall,
                    "agent_seconds_budget": agent_seconds, "official": _official(result)},
        "requests": {
            "arrivals": len(request_indices) if request_indices else (_count((receipt or {}).get("arrivals"))),
            "request_files": len(files["request"]), "effective_requests": len(files["effective-request"]),
            "responses": len(response_indices), "tool_bearing_requests": sum(tool_requests.values()) if tool_requests else None,
            "text_only_responses": text_only_responses if response_indices else None,
        },
        "d12_tool_calls": {"total": len(d12_calls) if has_calls else None, "by_tool": _sorted_counts(tool_counts),
                           "executed_matched_by_call_id": (sum(c["executed"] is True for c in d12_calls)
                                                           if has_requests else None),
                           "strict_writes": sum(bool(c["strict_write"]) for c in d12_calls) if has_calls else None,
                           "calls": d12_calls},
        "tool_results": {"total": len(exchanges) if has_requests else None,
                         "error_signal": sum(u.error_signal for u in exchanges) if has_requests else None,
                         "by_tool": {k_: by_tool_results[k_] for k_ in sorted(by_tool_results)},
                         "error_signal_method": "collective_context.ledger lexical heuristic"},
        "repeated_tool_calls": {"issued": repeats_issued, "executed": repeats_executed,
                                "match": "exact tool name + canonical JSON arguments"},
        "first_modify": first_modify,
        "consults": consult_summary,
        "consult_details": consults,
        "receipt": receipt_summary,
        "model_tokens": model_tokens,
    }


def _consult_summary(consults, *, expert_present, records_count, expert_malformed, trace_present, trace_count,
                     capture_incomplete, unplaced) -> dict[str, Any]:
    status: dict[str, Counter[str]] = {}
    packet_chars: dict[str, dict[str, list[float]]] = {}
    memo_elapsed: list[Any] = []
    trigger: Counter[str] = Counter()
    trigger_class: Counter[str] = Counter()
    annotation: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    linkage = {"delivered": Counter(), "undelivered": Counter()}
    packet_relative: dict[str, Counter[str]] = {}
    use_by_view: dict[str, Counter[str]] = {}
    for consult in consults:
        trigger[str(consult["trigger"])] += 1
        trigger_class[consult["trigger_class"]] += 1
        annotation[consult["annotation_label"]] += 1
        modes[str(consult["view"]["mode"])] += 1
        memo_elapsed.append(consult["memo"]["elapsed_seconds"])
        for expert in consult["experts"]:
            status.setdefault(expert["actor"], Counter())[expert["status_class"]] += 1
            if expert["packet_chars"] is not None:
                packet_chars.setdefault(str(expert["packet_mode"]), {}).setdefault(
                    expert["actor"], []).append(expert["packet_chars"])
            if not consult["captured"]:
                continue
            link = expert["linkage"]
            label = link["label"] or "unavailable:" + str(link["label_unavailable_reason"])
            linkage["delivered" if expert["delivered_to_d12"] else "undelivered"][label] += 1
            if expert["delivered_to_d12"] and link["packet_relative"]["label"] is not None:
                packet_relative.setdefault(str(expert["packet_mode"]), Counter())[link["packet_relative"]["label"]] += 1
            use = expert["given_ref_use"]
            if use["given_ref_count"] is not None:
                slot = use_by_view.setdefault(str(expert["packet_mode"]), Counter())
                slot["given"] += use["given_ref_count"]
                slot["used"] += use["used_ref_count"] or 0
                if not expert["no_op"]:
                    slot["non_no_op_given"] += use["given_ref_count"]
                    slot["non_no_op_used"] += use["used_ref_count"] or 0
    if expert_present:
        source = "expert_io"
    elif trace_count:
        source = "gateway_trace"
    else:
        source = None
    expert_status = {}
    for actor in sorted(status):
        counts = {key: status[actor].get(key, 0) for key in (*EXPERT_STATUSES, "other")}
        total = sum(counts.values())
        expert_status[actor] = {**counts, "total": total,
                                "timeout_rate": round(counts["timeout"] / total, 6) if total else None}
    total_experts = sum(v["total"] for v in expert_status.values())
    total_timeouts = sum(v["timeout"] for v in expert_status.values())
    known_memo = [m for m in memo_elapsed if _number(m) is not None]
    return {
        "source": source, "count": (len(consults) + unplaced) if source is not None else None,
        "captured_count": sum(c["captured"] for c in consults) if expert_present else None,
        "capture_incomplete": capture_incomplete if expert_present else None,
        "uncaptured_unplaced": unplaced if expert_present else None,
        "expert_io_records": records_count if expert_present else None,
        "expert_io_malformed_lines": expert_malformed,
        "gateway_trace_count": trace_count if trace_present else None,
        "by_trigger": _sorted_counts(trigger), "by_trigger_class": _sorted_counts(trigger_class),
        "by_annotation": _sorted_counts(annotation),
        "observed_view_modes": _sorted_counts(modes),
        "expert_status": expert_status,
        "expert_timeout_rate": round(total_timeouts / total_experts, 6) if total_experts else None,
        "packet_chars_mean": {mode: {actor: {"mean": _mean(v), "n": len(v)} for actor, v in sorted(actors.items())}
                              for mode, actors in sorted(packet_chars.items())},
        "memo_elapsed_seconds": {"mean": _mean(memo_elapsed), "total": _sum_or_none(_number(m) for m in memo_elapsed),
                                 "known": len(known_memo), "missing": len(memo_elapsed) - len(known_memo)},
        "linkage_labels": ({key: _sorted_counts(value) for key, value in linkage.items()}
                           if source == "expert_io" else None),
        "packet_relative_labels_by_view": ({mode: _sorted_counts(c) for mode, c in sorted(packet_relative.items())}
                                           if source == "expert_io" else None),
        "given_ref_lexical_use_by_view": ({mode: _use_rates(c["given"], c["used"], c["non_no_op_given"],
                                                            c["non_no_op_used"])
                                           for mode, c in sorted(use_by_view.items())} if use_by_view else None),
        "view_relative_note": "packet_relative and given_ref_lexical_use are per view only; never pool across views",
    }


def _use_rates(given, used, given_active, used_active) -> dict[str, Any]:
    return {"given": given, "used": used, "rate": round(used / given, 6) if given else None,
            "non_no_op_given": given_active, "non_no_op_used": used_active,
            "non_no_op_rate": round(used_active / given_active, 6) if given_active else None}


# ---------------------------------------------------------------------------
# Matrix aggregation
# ---------------------------------------------------------------------------

class MixedModelProfilesError(ValueError):
    """Attempts from different model environments must not be pooled."""


class AmbiguousConditionError(ValueError):
    """A directory-name fallback would merge attempts whose condition is not determined."""


def _is_attempt_dir(path: Path) -> bool:
    data = _read_json(path / "result.json")
    if isinstance(data, Mapping) and ("agent_status" in data or "assignment" in data):
        return True
    assignment = _read_json(path / "assignment.json")
    return isinstance(assignment, Mapping) and isinstance(assignment.get("action"), str)


def discover_attempts(root: str | Path) -> list[Path]:
    """Attempt directories: a result.json with agent_status/assignment, or an assignment.json.

    An attempt killed before its result.json was written (watchdog SIGKILL) is
    still found by its assignment.json and reported as interrupted/unscored.
    """
    root = Path(root)
    found: list[Path] = []
    for current, dirs, _ in os.walk(root):
        path = Path(current)
        if _is_attempt_dir(path):
            found.append(path)
            dirs[:] = []
            continue
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
    return sorted(found)


def discover_orphan_jobs(root: str | Path, attempts: Sequence[Path]) -> list[Path]:
    """run_matrix job directories (job.json) with no attempt directory below them."""
    root = Path(root)
    orphans = []
    for current, dirs, files in os.walk(root):
        path = Path(current)
        depth = len(path.relative_to(root).parts)
        if "job.json" in files and not any(path == a or path in a.parents for a in attempts):
            orphans.append(path)
            dirs[:] = []
            continue
        dirs[:] = sorted(d for d in dirs if not d.startswith(".")) if depth < 2 else []
    return sorted(orphans)


def condition_label(attempt: Path, analysis: Mapping[str, Any], root: Path,
                    label: str | None) -> tuple[str, str, str | None]:
    """(condition, source, fallback directory).

    Priority: assignment.condition, protocol.condition (job protocol.json /
    registration), then --label, then the nearest ancestor below the root that is
    neither ``trial`` nor an action name, then the run root's name.
    """
    assignment = analysis.get("assignment") or {}
    condition = assignment.get("condition")
    if isinstance(condition, str) and condition.strip():
        return condition.strip(), "assignment.condition", None
    block = analysis.get("block") or {}
    protocol_condition = block.get("protocol_condition")
    if isinstance(protocol_condition, str) and protocol_condition.strip():
        return protocol_condition.strip(), "protocol.condition", None
    if label:
        return label, "--label", None
    try:
        parts = attempt.relative_to(root).parts
    except ValueError:
        parts = ()
    skip = {"trial"} | set(ACTION_NAMES)
    if isinstance(assignment.get("action"), str):
        skip.add(assignment["action"])
    for depth in range(len(parts) - 2, -1, -1):  # ancestors only, never the attempt directory itself
        if parts[depth] not in skip:
            return parts[depth], "directory_ancestor", "/".join(parts[: depth + 1])
    return root.name or str(root), "run_root_name", ""


def _check_condition_fallbacks(attempts: Sequence[Mapping[str, Any]]) -> None:
    problems: list[str] = []
    depths: dict[str, set[int]] = {}
    for analysis in attempts:
        if analysis["condition_source"] not in ("directory_ancestor", "run_root_name"):
            continue
        block = analysis["block"]
        if block["task"] is not None and block["task_source"] in ("protocol.json", "registration.protocol", "job_id") \
                and analysis["condition"] == block["task"]:
            problems.append(f"{analysis['relative_dir']}: the directory fallback condition "
                            f"{analysis['condition']!r} is the task name")
        directory = analysis["condition_dir"] or ""
        depths.setdefault(analysis["condition"], set()).add(len([p for p in directory.split("/") if p]))
    for condition, found in sorted(depths.items()):
        if len(found) > 1:
            problems.append(f"directory fallback condition {condition!r} comes from directories at different "
                            f"depths {sorted(found)}")
    if problems:
        raise AmbiguousConditionError("; ".join(problems) + "; record assignment.condition or pass --label")


def _assign_pools(attempts: Sequence[dict[str, Any]]) -> None:
    by_identity: dict[str, list[dict[str, Any]]] = {}
    for analysis in attempts:
        by_identity.setdefault(analysis["model_identity"]["identity_key"], []).append(analysis)
    for key, rows in by_identity.items():
        known = {(r["run_domain"]["domain"], r["run_domain"]["real_llm"]) for r in rows
                 if r["run_domain"]["source"] is not None}
        for row in rows:
            row["identity_adopted"] = False
            if len(known) <= 1:
                row["pool_key"] = key
            else:
                pair = ((row["run_domain"]["domain"], row["run_domain"]["real_llm"])
                        if row["run_domain"]["source"] is not None else ("unknown", None))
                row["pool_key"] = f"{key}:{_digest(pair)[:8]}"
    # A job that never created its attempt ran no model: it joins its run root's only identity.
    for row in attempts:
        if row["attempt_state"] == "not_created" and row["model_identity"]["identity_basis"] is None:
            same_root = {r["pool_key"] for r in attempts
                         if r["root_index"] == row["root_index"] and r["model_identity"]["identity_basis"] is not None}
            if len(same_root) == 1:
                row["pool_key"], row["identity_adopted"] = same_root.pop(), True


def _schedule_pin(root: Path) -> dict[str, Any] | None:
    schedule = _read_json(root / "schedule.json")
    if not isinstance(schedule, Mapping):
        return None
    tool = schedule.get("analysis_tool") if isinstance(schedule.get("analysis_tool"), Mapping) else {}
    expected = []
    for job in schedule.get("jobs") or []:
        if isinstance(job, Mapping) and isinstance(job.get("condition"), str):
            expected.append({"job_id": job.get("id"), "task": job.get("task"), "repeat": job.get("repeat"),
                             "optional_fill": job.get("optional_fill"), "condition": job["condition"],
                             "agent_seconds": _number(job.get("agent_seconds"))})
    mine = tool_identity()
    pinned_sha = tool.get("sha256") if isinstance(tool.get("sha256"), str) else None
    pinned_k = tool.get("k") if type(tool.get("k")) is int else None
    return {"schedule_hash": schedule.get("schedule_hash"), "pinned_tool_sha256": pinned_sha, "pinned_k": pinned_k,
            "tool_matches_pin": (pinned_sha == mine["sha256"]) if pinned_sha else None,
            "expected_jobs": expected}


def _finished(analysis: Mapping[str, Any]) -> bool:
    """A final attempt result; in run_matrix layouts the job's final result.json is required too."""
    job = analysis.get("job") or {}
    job_final = not job.get("job_json_present") or bool(job.get("job_result_present"))
    return analysis["attempt_state"] == "finished" and job_final


def _cell(analysis: Mapping[str, Any]) -> dict[str, Any]:
    outcome, block = analysis["outcome"], analysis["block"]
    official = outcome["official"]
    limit = _number(block["agent_seconds_limit"])
    wall = _number(outcome["agent_wall_seconds"])
    status = outcome["agent_status"]
    censored = None
    if wall is not None or status == "timeout":
        censored = status == "timeout" or (limit is not None and wall is not None and wall >= limit)
    infra = analysis["infrastructure"]
    finished = _finished(analysis)
    if not finished:
        reason = "interrupted"
    elif infra["excluded_from_primary"]:
        reason = "infrastructure_error" if infra["infrastructure_error"] else "infrastructure_suspect"
    elif not official["scored"]:
        reason = "unscored"
    else:
        reason = None
    tokens = analysis["model_tokens"]
    state = analysis["attempt_state"] if finished or analysis["attempt_state"] != "finished" else "job_interrupted"
    return {"attempt": analysis.get("relative_dir"), "job_id": block["job_id"], "state": state,
            "agent_status": status, "official_status": official["status"], "reward": official["reward"],
            "pass": official["pass"], "agent_seconds": wall, "censored": censored,
            "agent_seconds_limit": limit, "usable": reason is None, "excluded_reason": reason,
            "infrastructure_reasons": infra["error_reasons"] + infra["suspect_reasons"],
            "session": block.get("session"),
            "recorded_model_tokens": tokens.get("result_model_tokens"),
            "d12_completion_tokens": tokens.get("d12_completion_tokens"),
            "expert_completion_tokens": tokens.get("expert_completion_tokens")}


def _limit_key(limit: float | None) -> str:
    if limit is None:
        return "unknown"
    return str(int(limit)) if float(limit).is_integer() else str(limit)


def _time_summary(cells: Sequence[Mapping[str, Any]], limit: float | None, *, fraction: bool = False) -> dict[str, Any]:
    """Censored-aware summary: timeouts sit at the limit and never count as observed values."""
    values: list[tuple[float, bool]] = []
    for cell in cells:
        seconds, censored, cell_limit = cell["agent_seconds"], cell["censored"], cell["agent_seconds_limit"]
        bound = cell_limit if fraction else limit
        if fraction:
            if cell_limit is None:
                continue
            if censored:
                values.append((1.0, True))
            elif seconds is not None:
                values.append((round(seconds / cell_limit, 6), False))
            continue
        if censored:
            values.append((bound if bound is not None else (seconds or 0.0), True))
        elif seconds is not None:
            values.append((seconds, False))
    values.sort(key=lambda v: (v[0], v[1]))
    n = len(values)
    median, median_censored = None, None
    if n:
        middle = [values[n // 2]] if n % 2 else [values[n // 2 - 1], values[n // 2]]
        if any(c for _, c in middle):
            median_censored = True
        else:
            median, median_censored = round(statistics.fmean(v for v, _ in middle), 6), False
    cap = 1.0 if fraction else limit
    restricted = (round(statistics.fmean(min(v, cap) if cap is not None else v for v, _ in values), 6)
                  if values else None)
    observed = [v for v, c in values if not c]
    return {"unit": "fraction_of_limit" if fraction else "seconds", "limit": None if fraction else limit,
            "n": n, "censored": sum(c for _, c in values), "unknown": len(cells) - n,
            "median": median, "median_censored_at_limit": median_censored,
            "restricted_mean": restricted, "restricted_mean_is_lower_bound": any(c for _, c in values),
            "observed_min": min(observed) if observed else None, "observed_max": max(observed) if observed else None}


def _sign_test(x: int, y: int) -> float | None:
    n = x + y
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 6)


_CONTRAST_RANK = {"no_candidate": 0, "ctx_candidate_packet": 1, "ctx_full_history": 2, "ctx_static_shards": 3}


def _contrast_pairs(conditions: Sequence[str]) -> list[tuple[str, str]]:
    """(A, B) with the reference condition second (preregistered M2-C1 direction when names match)."""
    rank = {c: _CONTRAST_RANK.get(c, 10) for c in conditions}
    pairs = []
    for left, right in combinations(sorted(conditions), 2):
        if (rank[left], left) < (rank[right], right):
            left, right = right, left
        pairs.append((left, right))
    return sorted(pairs, key=lambda p: (rank[p[1]], p[1], rank[p[0]], p[0]))


def _contrast(blocks: Sequence[Mapping[str, Any]], a: str, b: str) -> dict[str, Any]:
    counts = Counter()
    differences: dict[str, list[float]] = {}
    for block in blocks:
        ca, cb = block["conditions"][a], block["conditions"][b]
        pa, pb = ca["pass"], cb["pass"]
        counts["both_pass" if pa and pb else "both_not_pass" if not pa and not pb
               else "a_only_pass" if pa else "b_only_pass"] += 1
        ta, tb, xa, xb = ca["agent_seconds"], cb["agent_seconds"], ca["censored"], cb["censored"]
        if xa and xb:
            counts["time_tie_both_censored"] += 1
        elif xa and tb is not None:
            counts["b_faster"] += 1
        elif xb and ta is not None:
            counts["a_faster"] += 1
        elif ta is None or tb is None:
            counts["time_unknown"] += 1
        else:
            counts["a_faster" if ta < tb else "b_faster" if tb < ta else "time_tie"] += 1
            differences.setdefault(_limit_key(block["agent_seconds_limit"]), []).append(round(ta - tb, 6))
    return {"a": a, "b": b, "complete_blocks": len(blocks),
            **{key: counts.get(key, 0) for key in ("both_pass", "both_not_pass", "a_only_pass", "b_only_pass")},
            "discordant": counts.get("a_only_pass", 0) + counts.get("b_only_pass", 0),
            "exact_sign_test_two_sided_p": _sign_test(counts.get("a_only_pass", 0), counts.get("b_only_pass", 0)),
            "agent_time": {"a_faster": counts.get("a_faster", 0), "b_faster": counts.get("b_faster", 0),
                           "tie": counts.get("time_tie", 0), "tie_both_censored": counts.get("time_tie_both_censored", 0),
                           "unknown": counts.get("time_unknown", 0),
                           "paired_difference_seconds_a_minus_b_by_limit": {
                               limit: {"n_both_uncensored": len(v), "median": _median(v)}
                               for limit, v in sorted(differences.items())}},
            "note": "descriptive; underpowered; time ordering uses censoring (a censored attempt is slower than an "
                    "uncensored one of the same block)"}


def _blocks(attempts: Sequence[Mapping[str, Any]], pins: Sequence[dict[str, Any] | None]) -> list[dict[str, Any]]:
    groups: dict[tuple, list[Mapping[str, Any]]] = {}
    observed: dict[tuple, set[str]] = {}
    for analysis in attempts:
        block = analysis["block"]
        key = (analysis["pool_key"], analysis["root_index"], block["task"], block["repeat"])
        groups.setdefault(key, []).append(analysis)
        observed.setdefault((analysis["pool_key"], analysis["root_index"]), set()).add(analysis["condition"])
    expected: dict[tuple, dict[str, Any]] = {}
    for root_index, pin in enumerate(pins):
        for job in (pin or {}).get("expected_jobs") or []:
            slot = expected.setdefault((root_index, job["task"], job["repeat"]),
                                       {"conditions": set(), "optional_fill": job["optional_fill"],
                                        "agent_seconds": job["agent_seconds"]})
            slot["conditions"].add(job["condition"])
    pools = sorted({a["pool_key"] for a in attempts})
    for (root_index, task, repeat), spec in expected.items():
        if not any(key[1:] == (root_index, task, repeat) for key in groups) and len(pools) <= 1:
            groups[(pools[0] if pools else None, root_index, task, repeat)] = []
    blocks = []
    for key in sorted(groups, key=lambda x: (str(x[0]), x[1], str(x[2]), x[3] if x[3] is not None else -1)):
        pool, root_index, task, repeat = key
        rows = groups[key]
        spec = expected.get((root_index, task, repeat))
        wanted = set(spec["conditions"]) if spec else set(observed.get((pool, root_index), set()))
        cells: dict[str, dict[str, Any]] = {}
        duplicates = []
        for row in rows:
            if row["condition"] in cells:
                duplicates.append(row["condition"])
            else:
                cells[row["condition"]] = _cell(row)
        missing = sorted(wanted - set(cells))
        unusable = {c: cell["excluded_reason"] for c, cell in sorted(cells.items()) if not cell["usable"]}
        limits = {cell["agent_seconds_limit"] for cell in cells.values() if cell["agent_seconds_limit"] is not None}
        if not limits and spec and spec["agent_seconds"] is not None:
            limits = {spec["agent_seconds"]}
        required_values = {row["block"]["required"] for row in rows}
        if spec and spec["optional_fill"] is not None:
            required, basis = not spec["optional_fill"], "schedule.json"
        elif len(required_values) == 1 and None not in required_values:
            required, basis = required_values.pop(), "protocol"
        else:
            required, basis = None, "unknown"
        sessions = sorted({str(c["session"]) for c in cells.values() if c["session"] is not None})
        reasons = []
        if task is None:
            reasons.append("task_unknown")
        if missing:
            reasons.append("missing_conditions")
        if unusable:
            reasons.append("excluded_or_unscored_attempts")
        if duplicates:
            reasons.append("duplicate_condition_attempts")
        if len(limits) > 1:
            reasons.append("mixed_agent_limits")
        blocks.append({"identity": pool, "root_index": root_index, "task": task, "repeat": repeat,
                       "required": required, "required_basis": basis,
                       "agent_seconds_limit": next(iter(limits)) if len(limits) == 1 else None,
                       "expected_conditions": sorted(wanted), "conditions": cells, "missing": missing,
                       "unusable": unusable, "duplicates": sorted(duplicates), "started": bool(rows),
                       "sessions": sessions, "split_across_sessions": len(sessions) > 1,
                       "complete": not reasons, "incomplete_reasons": reasons})
    return blocks


def _block_summary(blocks: Sequence[Mapping[str, Any]], conditions: Sequence[str]) -> dict[str, Any]:
    complete = [b for b in blocks if b["complete"]]

    def outcomes(selected, *, counts_only=False):
        by_condition = {}
        for condition in conditions:
            cells = [b["conditions"][condition] for b in selected if condition in b["conditions"]]
            passes = sum(c["pass"] is True for c in cells)
            by_limit: dict[str, list[Mapping[str, Any]]] = {}
            for cell in cells:
                by_limit.setdefault(_limit_key(cell["agent_seconds_limit"]), []).append(cell)
            tokens = [c["recorded_model_tokens"] for c in cells]
            known = [t for t in tokens if _number(t) is not None]
            entry = {"n_blocks": len(cells), "pass": passes, "not_pass": len(cells) - passes,
                     "pass_rate": round(passes / len(cells), 6) if cells else None}
            if not counts_only:
                entry.update(
                    agent_seconds_by_limit={limit: _time_summary(items, _number(items[0]["agent_seconds_limit"]))
                                            for limit, items in sorted(by_limit.items())},
                    agent_time_fraction_of_limit=_time_summary(cells, None, fraction=True),
                    recorded_model_tokens={"known": len(known), "null": len(tokens) - len(known),
                                           "median_known": _median(known)},
                    d12_completion_tokens=_dist(c["d12_completion_tokens"] for c in cells),
                    expert_completion_tokens=_dist(c["expert_completion_tokens"] for c in cells))
            by_condition[condition] = entry
        return by_condition

    not_split = [b for b in complete if not b["split_across_sessions"]]
    # Sensitivity: blocks whose only defect is excluded/unscored attempts with a final result, re-added as not pass.
    readded = []
    for block in blocks:
        if block["complete"] or block["task"] is None or block["missing"] or block["duplicates"]:
            continue
        reasons = {cell.get("excluded_reason") for cell in block["conditions"].values() if not cell.get("usable", True)}
        if (all(cell["state"] == "finished" for cell in block["conditions"].values())
                and reasons and reasons <= {"unscored"}):
            readded.append({**block, "conditions": {c: {**cell, "pass": bool(cell["pass"])}
                                                    for c, cell in block["conditions"].items()}})
    return {
        "blocks_total": len(blocks), "blocks_complete": len(complete),
        "blocks_not_started": sum(not b["started"] for b in blocks),
        "required_basis": _sorted_counts(Counter(b["required_basis"] for b in blocks)),
        "incomplete_blocks": [{"task": b["task"], "repeat": b["repeat"], "reasons": b["incomplete_reasons"],
                               "missing": b["missing"], "unusable": b["unusable"], "duplicates": b["duplicates"]}
                              for b in blocks if not b["complete"]],
        "split_blocks": [{"task": b["task"], "repeat": b["repeat"], "sessions": b["sessions"]}
                         for b in complete if b["split_across_sessions"]],
        "by_condition": outcomes(complete),
        "paired_contrasts": [_contrast(complete, a, b) for a, b in _contrast_pairs(conditions)],
        "sensitivity": {
            "without_split_blocks": {"blocks": len(not_split),
                                     "by_condition": outcomes(not_split, counts_only=True)},
            "note": ("without_split_blocks drops blocks whose jobs ran in different sessions; "
                     "unscored_readded_as_not_pass re-adds blocks whose only defect is unscored attempts (excluded_reason "
                     "'unscored') with a final result.json: unscored attempts count as not pass, scored ones keep "
                     "their outcome; infrastructure-suspect or infrastructure-error blocks are never re-added"),
            "unscored_readded_as_not_pass": {"blocks": len(complete) + len(readded),
                                             "by_condition": outcomes(list(complete) + readded,
                                                                      counts_only=True)},
        },
    }


def _delivery_table(attempts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = {}
    excluded = 0
    for analysis in attempts:
        if analysis["infrastructure"]["excluded_from_primary"]:
            excluded += 1
            continue
        for consult in analysis["consult_details"]:
            view = consult["view"].get("requested_mode") or consult["view"].get("mode")
            for expert in consult["experts"]:
                key = (analysis["pool_key"], analysis["condition"], str(view), consult["task_request_index"],
                       consult["trigger_class"], expert["actor"])
                groups.setdefault(key, []).append((consult, expert))
    rows = []
    for key in sorted(groups, key=lambda x: (x[0], x[1], x[2], x[3] if x[3] is not None else 1 << 30, x[4], x[5])):
        items = groups[key]
        statuses = Counter(e["status_class"] for _, e in items)
        known = [e["delivered_to_d12"] for _, e in items if e["delivered_to_d12"] is not None]
        rows.append({
            "identity": key[0], "condition": key[1], "view_requested": key[2], "task_request_ordinal": key[3],
            "trigger_class": key[4], "actor": key[5], "n": len(items),
            "status": {s: statuses.get(s, 0) for s in (*EXPERT_STATUSES, "other")},
            "delivered": sum(known), "delivered_known": len(known),
            "delivered_rate": round(sum(known) / len(known), 6) if known else None,
            "view_effective": _sorted_counts(Counter(str(e["packet_mode"]) for _, e in items)),
            "view_fallback": sum(bool(c["view"].get("fallback_error")) for c, e in items if e["actor"] in CANDIDATE_ACTORS),
            "captured": sum(c["captured"] for c, _ in items),
            "packet_chars": _dist(e["packet_chars"] for _, e in items),
            "prompt_tokens": _dist(e["usage"]["prompt_tokens"] for _, e in items),
            "cached_tokens": _dist(e["cached_tokens"] for _, e in items),
            "elapsed_seconds": _dist(e["elapsed_seconds"] for _, e in items),
        })
    return {"grain": "condition x requested view x task request ordinal x trigger x expert",
            "excluded_infrastructure_attempts": excluded, "rows": rows}


def _reach_table(attempts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    points: dict[tuple, dict[str, Any]] = {}
    auto: dict[tuple, dict[str, Any]] = {}
    for analysis in attempts:
        if analysis["infrastructure"]["excluded_from_primary"]:
            continue
        base = (analysis["pool_key"], analysis["condition"])
        receipt_points = (analysis["receipt"] or {}).get("consult_points")
        for point in receipt_points or []:
            key = (*base, point.get("point_index"), point.get("task_request_index"))
            slot = points.setdefault(key, {"attempts": 0, "reached": 0, "consulted": 0, "statuses": Counter()})
            slot["attempts"] += 1
            slot["reached"] += int(bool(point.get("reached")))
            slot["consulted"] += int(point.get("status") == "consulted")
            slot["statuses"][str(point.get("status"))] += 1
        slot = auto.setdefault(base, {"attempts": 0, "auto_consults": 0, "ordinals": Counter(),
                                      "subclasses": Counter()})
        slot["attempts"] += 1
        for consult in analysis["consult_details"]:
            if consult["trigger_class"] == "auto":
                slot["auto_consults"] += 1
                slot["ordinals"][str(consult["task_request_index"])] += 1
                slot["subclasses"][str(consult.get("auto_subclass"))] += 1
    return {
        "forced_points": [{"identity": k[0], "condition": k[1], "point_index": k[2], "task_request_ordinal": k[3],
                           "attempts": v["attempts"], "reached": v["reached"], "consulted": v["consulted"],
                           "reach_rate": round(v["reached"] / v["attempts"], 6) if v["attempts"] else None,
                           "consulted_rate": round(v["consulted"] / v["attempts"], 6) if v["attempts"] else None,
                           "statuses": _sorted_counts(v["statuses"])}
                          for k, v in sorted(points.items(), key=lambda kv: tuple(str(x) for x in kv[0]))],
        "auto_consults": [{"identity": k[0], "condition": k[1], "attempts": v["attempts"],
                           "auto_consults": v["auto_consults"],
                           "per_attempt_mean": round(v["auto_consults"] / v["attempts"], 6) if v["attempts"] else None,
                           "by_ordinal": _sorted_counts(v["ordinals"]),
                           "by_subclass": _sorted_counts(v["subclasses"])}
                          for k, v in sorted(auto.items())],
        "note": "descriptive; reach depends on the condition (post-treatment) and the same ordinal is not the same state",
    }


def _group_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if r["outcome"]["official"]["scored"]]
    statuses = Counter(str(r["outcome"]["agent_status"]) for r in rows)
    expert: dict[str, Counter[str]] = {}
    linkage = {"delivered": Counter(), "undelivered": Counter()}
    packet_relative: dict[str, Counter[str]] = {}
    use_by_view: dict[str, Counter[str]] = {}
    triggers: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    consult_counts = []
    packet: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        summary = row["consults"]
        consult_counts.append(summary["count"])
        triggers.update(summary["by_trigger_class"])
        modes.update(summary["observed_view_modes"])
        for actor, counts in summary["expert_status"].items():
            slot = expert.setdefault(actor, Counter())
            for key in (*EXPERT_STATUSES, "other"):
                slot[key] += counts[key]
        for key in linkage:
            linkage[key].update((summary["linkage_labels"] or {}).get(key) or {})
        for mode, counts in (summary["packet_relative_labels_by_view"] or {}).items():
            packet_relative.setdefault(mode, Counter()).update(counts)
        for mode, rates in (summary["given_ref_lexical_use_by_view"] or {}).items():
            slot = use_by_view.setdefault(mode, Counter())
            for key in ("given", "used", "non_no_op_given", "non_no_op_used"):
                slot[key] += rates[key]
        for detail in row["consult_details"]:
            for item in detail["experts"]:
                if item["packet_chars"] is not None:
                    packet.setdefault(str(item["packet_mode"]), {}).setdefault(item["actor"], []).append(item["packet_chars"])
    expert_status = {}
    for actor in sorted(expert):
        counts = {key: expert[actor].get(key, 0) for key in (*EXPERT_STATUSES, "other")}
        total = sum(counts.values())
        expert_status[actor] = {**counts, "total": total,
                                "timeout_rate": round(counts["timeout"] / total, 6) if total else None}
    total = sum(v["total"] for v in expert_status.values())
    timeouts = sum(v["timeout"] for v in expert_status.values())
    known_consults = [c for c in consult_counts if c is not None]
    tokens = [r["model_tokens"] for r in rows]
    complete = [t for t in tokens if t["usage_complete"] is True]
    shares = [(r["first_modify"] or {}).get("elapsed_share_at_request_arrival") for r in rows]
    cells = [_cell(r) for r in rows if _finished(r)]
    by_limit: dict[str, list[Mapping[str, Any]]] = {}
    for cell in cells:
        by_limit.setdefault(_limit_key(cell["agent_seconds_limit"]), []).append(cell)
    return {
        "n": len(rows),
        "pass_count": sum(r["outcome"]["official"]["pass"] is True for r in rows),
        "not_pass_count": sum(r["outcome"]["official"]["pass"] is False for r in rows),
        "unscored_count": len(rows) - len(scored),
        "interrupted_count": sum(not _finished(r) for r in rows),
        "infrastructure_excluded_count": sum(r["infrastructure"]["excluded_from_primary"] for r in rows),
        "agent_status": _sorted_counts(statuses),
        "agent_seconds_by_limit": {limit: _time_summary(items, _number(items[0]["agent_seconds_limit"]))
                                   for limit, items in sorted(by_limit.items())},
        "consults": {"total": sum(known_consults) if known_consults else None,
                     "mean_per_attempt": _mean(known_consults),
                     "attempts_without_consult_record": len(consult_counts) - len(known_consults),
                     "attempts_without_expert_io": sum(r["consults"]["source"] != "expert_io" for r in rows),
                     "attempts_capture_incomplete": sum(bool(r["consults"]["capture_incomplete"]) for r in rows),
                     "by_trigger_class": _sorted_counts(triggers)},
        "observed_view_modes": _sorted_counts(modes),
        "expert_status": expert_status,
        "expert_timeout_rate": round(timeouts / total, 6) if total else None,
        "linkage_labels": {key: _sorted_counts(value) for key, value in linkage.items()},
        "packet_relative_labels_by_view": {m: _sorted_counts(c) for m, c in sorted(packet_relative.items())},
        "given_ref_lexical_use_by_view": {m: _use_rates(c["given"], c["used"], c["non_no_op_given"], c["non_no_op_used"])
                                          for m, c in sorted(use_by_view.items())},
        "packet_chars_mean": {mode: {actor: {"mean": _mean(v), "n": len(v)} for actor, v in sorted(a.items())}
                              for mode, a in sorted(packet.items())},
        "first_modify_share_at_arrival": {"heuristic": True, "n": sum(_number(s) is not None for s in shares),
                                          "median": _median(shares), "mean": _mean(shares)},
        "repeated_executed_calls_mean": _mean((r["repeated_tool_calls"]["executed"] or {}).get("repeated_call_count")
                                              for r in rows),
        "model_tokens": {"attempts_usage_complete": len(complete),
                         "attempts_usage_incomplete_or_missing": len(rows) - len(complete),
                         "completion_tokens_complete_attempts": _sum_or_none(t["completion_tokens"] for t in complete),
                         "total_tokens_complete_attempts": _sum_or_none(t["total_tokens"] for t in complete)},
    }


def analyze_matrix(roots: Sequence[str | Path], *, k: int = DEFAULT_K, label: str | None = None,
                   allow_mixed: bool = False) -> dict[str, Any]:
    attempts: list[dict[str, Any]] = []
    pins: list[dict[str, Any] | None] = []
    for root_index, root in enumerate(roots):
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(f"run root is not a directory: {root}")
        pins.append(_schedule_pin(root))
        found = discover_attempts(root)
        paths = list(found)
        for job_dir in discover_orphan_jobs(root, found):
            protocol = _mapping(_read_json(job_dir / "protocol.json")) or {}
            arms = protocol.get("arms") if isinstance(protocol.get("arms"), list) else []
            action = str(arms[0]) if arms else "UNKNOWN_ACTION"
            paths.append(job_dir / "trial" / action)
        for path in paths:
            analysis = analyze_attempt(path, k=k, stop=root)
            if analysis["assignment"].get("action") is None and analysis["attempt_state"] == "not_created":
                analysis["assignment"]["action"] = path.name
            condition, source, directory = condition_label(path, analysis, root, label)
            try:
                relative = str(path.relative_to(root))
            except ValueError:
                relative = path.name
            analysis.update(condition=condition, condition_source=source, condition_dir=directory,
                            root_index=root_index, relative_dir=relative)
            block = analysis["block"]
            if block["task"] is None and source == "directory_ancestor" and directory and "/" in directory:
                block["task"], block["task_source"] = directory.rsplit("/", 2)[-2], "directory_parent_of_condition"
            attempts.append(analysis)
    _check_condition_fallbacks(attempts)
    _assign_pools(attempts)
    identities: dict[str, dict[str, Any]] = {}
    for analysis in attempts:
        identity = analysis["model_identity"]
        slot = identities.setdefault(analysis["pool_key"], {**identity, "run_domains": [], "attempts": []})
        slot["attempts"].append(analysis["attempt_dir"])
        domain = [analysis["run_domain"]["domain"], analysis["run_domain"]["real_llm"]]
        if domain not in slot["run_domains"]:
            slot["run_domains"].append(domain)
    inconsistent = [a for a in attempts if a["model_identity"]["endpoint_consistent"] is False]
    if (len(identities) > 1 or inconsistent) and not allow_mixed:
        listing = "; ".join(f"{key}: variant={value['model_variant']} basis={value['identity_basis']} "
                            f"sources={value['sources']} domains={value['run_domains']} "
                            f"endpoint_mismatches={value['endpoint_mismatches']} attempts={len(value['attempts'])}"
                            for key, value in identities.items())
        raise MixedModelProfilesError(
            "model profile identities differ or endpoint.json disagrees with model-profile.json; refusing to "
            f"aggregate across model variants (pass --allow-mixed to report each identity separately): {listing}")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for analysis in attempts:
        groups.setdefault((analysis["pool_key"], analysis["condition"]), []).append(analysis)
    conditions = []
    for (identity_key, condition), rows in sorted(groups.items()):
        by_action: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            by_action.setdefault(str(row["assignment"].get("action")), []).append(row)
        conditions.append({
            "condition": condition, "identity_key": identity_key,
            "condition_sources": _sorted_counts(Counter(r["condition_source"] for r in rows)),
            "condition_fallback_dirs": sorted({r["condition_dir"] for r in rows if r["condition_dir"] is not None}),
            **_group_summary(rows),
            "by_action": {action: _group_summary(items) for action, items in sorted(by_action.items())},
            "attempt_dirs": [r["attempt_dir"] for r in rows],
        })
    blocks = _blocks(attempts, pins)
    primary, fill = {}, {}
    for pool in sorted(identities):
        names = sorted({a["condition"] for a in attempts if a["pool_key"] == pool})
        mine = [b for b in blocks if b["identity"] == pool]
        primary[pool] = _block_summary([b for b in mine if b["required"] is not False], names)
        fill_blocks = [b for b in mine if b["required"] is False]
        fill[pool] = _block_summary(fill_blocks, names) if fill_blocks else None
    tool = tool_identity()
    return {
        "schema_version": MATRIX_SCHEMA, "tool": tool, "analysis_kind": "descriptive_lexical_observational",
        "causal_claims": False, "contains_task_private_content": True, "method_note": METHOD_NOTE,
        "block_note": BLOCK_NOTE, "k": k, "roots": [str(Path(r)) for r in roots],
        "pins": [{"root": str(Path(r)), **(pin or {"schedule_hash": None, "pinned_tool_sha256": None,
                                                   "pinned_k": None, "tool_matches_pin": None}),
                  "k_matches_pin": (pin["pinned_k"] == k) if pin and pin.get("pinned_k") is not None else None}
                 for r, pin in zip(roots, pins)],
        "attempt_count": len(attempts),
        "mixed_model_identities": len(identities) > 1,
        "model_identities": {key: {k_: v for k_, v in value.items() if k_ != "identity_key"}
                             for key, value in sorted(identities.items())},
        "primary": primary, "fill": fill,
        "blocks": blocks,
        "excluded_or_interrupted": [
            {"attempt": a["relative_dir"], "condition": a["condition"], "task": a["block"]["task"],
             "repeat": a["block"]["repeat"],
             "state": a["attempt_state"] if _finished(a) or a["attempt_state"] != "finished" else "job_interrupted",
             "agent_status": a["outcome"]["agent_status"], "official_status": a["outcome"]["official"]["status"],
             "infrastructure": {key: a["infrastructure"][key] for key in
                                ("infrastructure_error", "error_reasons", "infrastructure_suspect", "suspect_reasons")}}
            for a in attempts if not _finished(a) or a["infrastructure"]["excluded_from_primary"]],
        "delivery": _delivery_table(attempts),
        "reach": _reach_table(attempts),
        "conditions": conditions,
        "attempts": attempts,
    }


# ---------------------------------------------------------------------------
# Same-state view reconstruction (zero GPU)
# ---------------------------------------------------------------------------

def _messages(path: Path | None) -> list[dict[str, Any]] | None:
    body = _read_json(path)
    if isinstance(body, Mapping) and isinstance(body.get("messages"), list):
        return [m for m in body["messages"] if isinstance(m, Mapping)]
    return None


def _ref_set_compare(left: Sequence[str], right: Sequence[str]) -> dict[str, Any]:
    a, b = set(left), set(right)
    union = a | b
    return {"shared": len(a & b), "only_left": len(a - b), "only_right": len(b - a),
            "jaccard": round(len(a & b) / len(union), 6) if union else None}


def reconstruct_attempt(attempt_dir: str | Path, *, requests: Sequence[int] | None = None,
                        budgets: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Rebuild all three expert views at each consult's request history (no model calls).

    A same-state, packet-level comparison independent of which condition ran: for
    every consult (captured, trace-only, receipt point, or an explicit request
    index) the candidate_packet, full_history and static_shards views are built
    with ``collective_context.build_expert_views`` from that request's history,
    and the evidence refs each view would give D16 and D9 are compared.
    """
    attempt = Path(attempt_dir)
    control = attempt / "service" / "control"
    files = _control_files(control)
    analysis = analyze_attempt(attempt)
    merged = normalize_budgets(budgets)
    expert_rows, _ = _read_jsonl(attempt / "service" / "expert-io.jsonl")
    captured = {r.get("consult_sequence"): r for r in expert_rows or [] if isinstance(r, Mapping)}
    targets: dict[int, dict[str, Any]] = {}
    for consult in analysis["consult_details"]:
        if consult["request_index"] is not None:
            targets.setdefault(consult["request_index"], {
                "source": "expert_io" if consult["captured"] else "gateway_trace",
                "consult_sequence": consult["consult_sequence"], "trigger_class": consult["trigger_class"],
                "task_request_index": consult["task_request_index"], "captured_view": consult["view"]["mode"]})
    for point in (analysis["receipt"] or {}).get("consult_points") or []:
        if type(point.get("arrival_index")) is int:
            targets.setdefault(point["arrival_index"], {
                "source": "receipt.consult_points", "consult_sequence": None, "trigger_class": "forced_point",
                "task_request_index": point.get("task_request_index"), "captured_view": None})
    for index in requests or []:
        targets.setdefault(index, {"source": "explicit_request", "consult_sequence": None, "trigger_class": None,
                                   "task_request_index": None, "captured_view": None})
    consults = []
    for request_index in sorted(targets):
        target = targets[request_index]
        executor = _messages(files["effective-request"].get(request_index)) or _messages(files["request"].get(request_index))
        raw = _messages(files["request"].get(request_index)) or executor
        entry: dict[str, Any] = {"request_index": request_index, **target, "error": None, "views": {},
                                 "overlap_between_views": {}, "overlap_between_experts": {}, "capture_check": None}
        if executor is None:
            entry["error"] = "request_history_unavailable"
            consults.append(entry)
            continue
        entry["history_message_count"] = len(raw)
        given: dict[str, dict[str, list[str]]] = {}
        for mode in VIEW_MODES:
            try:
                views = build_expert_views(mode, executor, raw, actors=CANDIDATE_ACTORS, budgets=merged)
            except Exception as error:  # a failing view is a finding, not a crash
                entry["views"][mode] = {"error": type(error).__name__}
                continue
            actors = {}
            for actor in CANDIDATE_ACTORS:
                meta = views.meta.get("actors", {}).get(actor, {})
                raw_refs = [r for r in meta.get("raw_refs") or [] if isinstance(r, str)]
                summarized = [r for r in meta.get("summarized_refs") or [] if isinstance(r, str)]
                tool_refs = [r for r in raw_refs + summarized if r.startswith("tool")]
                given.setdefault(mode, {})[actor] = tool_refs
                actors[actor] = {"packet_chars": meta.get("packet_chars"),
                                 "raw_tool_refs": [r for r in raw_refs if r.startswith("tool")],
                                 "summarized_refs": summarized,
                                 "user_refs": [r for r in raw_refs if r.startswith("user")],
                                 "omitted_ref_count": len(meta.get("omitted_refs") or []),
                                 "truncated_refs": list(meta.get("truncated_refs") or []),
                                 "given_tool_ref_count": len(set(tool_refs))}
            entry["views"][mode] = {"error": None, "view_version": views.meta.get("view_version"),
                                    "budgets": views.meta.get("budgets"),
                                    "ledger_tool_exchanges": (views.meta.get("ledger") or {}).get("tool_exchanges"),
                                    "actors": actors}
        for actor in CANDIDATE_ACTORS:
            for left, right in combinations(VIEW_MODES, 2):
                if actor in given.get(left, {}) and actor in given.get(right, {}):
                    entry["overlap_between_views"].setdefault(actor, {})[f"{left}|{right}"] = _ref_set_compare(
                        given[left][actor], given[right][actor])
        for mode in VIEW_MODES:
            refs = given.get(mode, {})
            if all(actor in refs for actor in CANDIDATE_ACTORS):
                entry["overlap_between_experts"][mode] = _ref_set_compare(*(refs[a] for a in CANDIDATE_ACTORS))
        record = captured.get(target["consult_sequence"]) if target["consult_sequence"] is not None else None
        if record is not None:
            entry["capture_check"] = _capture_check(record, executor, raw)
        consults.append(entry)
    return {"schema_version": RECONSTRUCT_SCHEMA, "tool": tool_identity(), "attempt_dir": str(attempt),
            "analysis_kind": "same_state_packet_reconstruction", "model_calls": 0, "causal_claims": False,
            "contains_task_private_content": True, "view_modes": list(VIEW_MODES),
            "budgets_used": merged, "budgets_source": "--budgets" if budgets else "collective_context defaults",
            "note": ("Views rebuilt from each consult's request history (effective request for D12's context, original "
                     "request for the evidence). Packet-level only: what each view would have given each expert at "
                     "the same state; expert outputs are not reproduced."),
            "condition": analysis["assignment"].get("condition"), "consults": consults}


def _capture_check(record: Mapping[str, Any], executor, raw) -> dict[str, Any]:
    """Does the reconstruction reproduce the captured D16/D9 packets byte for byte?"""
    context = record.get("expert_context") if isinstance(record.get("expert_context"), Mapping) else {}
    view_private = record.get("view_private") if isinstance(record.get("view_private"), Mapping) else {}
    mode = context.get("mode")
    out: dict[str, Any] = {"captured_mode": mode, "fallback_error": context.get("fallback_error"),
                           "executor_message_count_captured": record.get("executor_message_count"),
                           "executor_message_count_reconstructed": len(executor),
                           "raw_message_count_captured": record.get("raw_message_count"),
                           "raw_message_count_reconstructed": len(raw), "actors": {}, "error": None}
    if mode not in VIEW_MODES or context.get("fallback_error"):
        out["error"] = "captured_view_not_reconstructible"
        return out
    captured_budgets = view_private.get("budgets") if isinstance(view_private.get("budgets"), Mapping) else None
    try:
        views = build_expert_views(mode, executor, raw, actors=CANDIDATE_ACTORS,
                                   budgets={mode: captured_budgets} if captured_budgets and mode != "candidate_packet"
                                   else None)
    except Exception as error:
        out["error"] = type(error).__name__
        return out
    for expert in record.get("experts") or []:
        actor = str(expert.get("actor")) if isinstance(expert, Mapping) else None
        if actor not in CANDIDATE_ACTORS:
            continue
        messages = expert.get("input_messages")
        content = messages[1].get("content") if isinstance(messages, list) and len(messages) > 1 \
            and isinstance(messages[1], Mapping) else None
        rebuilt = json.dumps(views.context_by_actor.get(actor), ensure_ascii=False, separators=(",", ":"),
                             allow_nan=False)
        out["actors"][actor] = {"matches_capture": (content == rebuilt) if isinstance(content, str) else None,
                                "captured_chars": len(content) if isinstance(content, str) else None,
                                "reconstructed_chars": len(rebuilt)}
    return out


# ---------------------------------------------------------------------------
# Markdown (no task content beyond task names and job/attempt-relative paths)
# ---------------------------------------------------------------------------

def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _time_cell(summary: Mapping[str, Any] | None) -> str:
    if not summary or not summary["n"]:
        return "n/a"
    unit = "" if summary["unit"] == "fraction_of_limit" else "s"
    digits = 3 if summary["unit"] == "fraction_of_limit" else 1
    median = (f">={_fmt(summary['limit'] if summary['limit'] is not None else 1.0, digits)}{unit}"
              if summary["median_censored_at_limit"] else f"{_fmt(summary['median'], digits)}{unit}")
    bound = ">=" if summary["restricted_mean_is_lower_bound"] else ""
    return (f"median {median}; rmean {bound}{_fmt(summary['restricted_mean'], digits)}{unit}; "
            f"n={summary['n']}, censored={summary['censored']}")


def _attempt_cell(cell: Mapping[str, Any] | None) -> str:
    if cell is None:
        return "missing"
    if not cell["usable"]:
        return f"excluded: {cell['excluded_reason']}"
    outcome = "PASS" if cell["pass"] else "not pass"
    if cell["censored"]:
        seconds = f">={_fmt(cell['agent_seconds_limit'], 0)}s (timeout)"
    else:
        seconds = f"{_fmt(cell['agent_seconds'], 1)}s"
    return f"{outcome} {seconds}"


def render_markdown(matrix: Mapping[str, Any]) -> str:
    tool = matrix["tool"]
    lines = ["# M2-C1 descriptive analysis", "",
             "Lexical/observational description only; overlap with D12's next tool calls is not adoption and no "
             "causal effect is claimed. Missing values are shown as n/a.", "",
             f"Analysis tool `{tool['module']}` sha256 `{tool['sha256']}`; K = {matrix['k']}; "
             f"attempts = {matrix['attempt_count']}.", ""]
    for pin in matrix["pins"]:
        if pin.get("pinned_tool_sha256"):
            lines.append(f"- run root pin: tool sha256 {pin['pinned_tool_sha256'][:16]}... "
                         f"({'matches' if pin['tool_matches_pin'] else 'DOES NOT MATCH'} this tool); "
                         f"pinned K = {pin['pinned_k']} ({'matches' if pin['k_matches_pin'] else 'differs'})")
        else:
            lines.append("- run root pin: none recorded (no schedule.json analysis_tool)")
    for key, identity in matrix["model_identities"].items():
        models = identity.get("configured_models") or {}
        lines.append(f"- model identity `{key[:8]}`: variant={identity.get('model_variant')}, basis="
                     f"{identity.get('identity_basis')}, domains={identity.get('run_domains')}, models="
                     + (", ".join(f"{a}={m}" for a, m in models.items()) if models else "n/a"))
    lines += ["", BLOCK_NOTE, ""]
    for pool, summary in matrix["primary"].items():
        lines += _render_block_summary("Primary: complete required (task, repeat) blocks", pool, summary, matrix)
        fill = matrix["fill"].get(pool)
        if fill:
            lines += _render_block_summary("Fill repeats (reported separately, never pooled)", pool, fill, matrix,
                                           fill=True)
    excluded = matrix["excluded_or_interrupted"]
    lines += ["## Excluded, interrupted or unscored attempts", ""]
    if excluded:
        lines += ["| attempt | condition | task | repeat | state | agent | verifier | reasons |",
                  "|---|---|---|---|---|---|---|---|"]
        for item in excluded:
            infra = item["infrastructure"]
            lines.append(f"| {item['attempt']} | {item['condition']} | {item['task']} | {item['repeat']} | "
                         f"{item['state']} | {item['agent_status']} | {item['official_status']} | "
                         f"{', '.join(infra['error_reasons'] + infra['suspect_reasons']) or '-'} |")
    else:
        lines.append("None.")
    lines += ["", "## Expert delivery by view x ordinal x expert",
              "", "Infrastructure-excluded attempts are left out "
              f"({matrix['delivery']['excluded_infrastructure_attempts']}). Status counts ok/timeout/truncated/"
              "error/empty/other; delivered = opinion placed in D12's guidance (n/a when not captured).", "",
              "| condition | view | ordinal | trigger | expert | n | ok | timeout | trunc | err/empty/other | "
              "delivered | fallback | packet chars (median) | prompt tok (median) | cached tok (median, n) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in matrix["delivery"]["rows"]:
        status = row["status"]
        delivered = (f"{row['delivered']}/{row['delivered_known']}" if row["delivered_known"] else "n/a")
        lines.append(
            f"| {row['condition']} | {row['view_requested']} | {_fmt(row['task_request_ordinal'])} | "
            f"{row['trigger_class']} | {row['actor']} | {row['n']} | {status['ok']} | {status['timeout']} | "
            f"{status['truncated']} | {status['error'] + status['empty'] + status['other']} | {delivered} | "
            f"{row['view_fallback']} | {_fmt(row['packet_chars']['median'], 0)} | "
            f"{_fmt(row['prompt_tokens']['median'], 0)} | {_fmt(row['cached_tokens']['median'], 0)} "
            f"(n={row['cached_tokens']['n']}) |")
    reach = matrix["reach"]
    lines += ["", "## Consult point reach (descriptive; post-treatment)", "",
              "| condition | point | ordinal | attempts | reached | consulted |", "|---|---|---|---|---|---|"]
    for row in reach["forced_points"]:
        lines.append(f"| {row['condition']} | {row['point_index']} | {row['task_request_ordinal']} | "
                     f"{row['attempts']} | {row['reached']} | {row['consulted']} |")
    lines += ["", "| condition | attempts | auto (Soft16 etc.) consults | per attempt | by ordinal |",
              "|---|---|---|---|---|"]
    for row in reach["auto_consults"]:
        ordinals = ", ".join(f"{k}:{v}" for k, v in row["by_ordinal"].items()) or "-"
        lines.append(f"| {row['condition']} | {row['attempts']} | {row['auto_consults']} | "
                     f"{_fmt(row['per_attempt_mean'], 2)} | {ordinals} |")
    lines += ["", "## All attempts by condition (descriptive, not the primary table)", "",
              "Linkage labels are relative to D12's trajectory (delivered expert outputs only); packet-relative "
              "labels are in the JSON per view and are never compared across views.", "",
              "| identity | condition | action | n | pass | not pass | unscored | interrupted | infra-excluded | "
              "consults | expert timeout rate | no_op | no_overlap | generic_only | in_trajectory | "
              "novel_to_trajectory | unavailable |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def row(identity, condition, action, summary):
        delivered = summary["linkage_labels"]["delivered"]
        unavailable = sum(v for k_, v in delivered.items() if k_.startswith("unavailable"))
        rate = summary["expert_timeout_rate"]
        lines.append("| " + " | ".join([
            identity[:8], condition, action, str(summary["n"]), str(summary["pass_count"]),
            str(summary["not_pass_count"]), str(summary["unscored_count"]), str(summary["interrupted_count"]),
            str(summary["infrastructure_excluded_count"]), _fmt(summary["consults"]["total"]),
            "n/a" if rate is None else f"{rate:.0%}",
            str(delivered.get("no_op", 0)), str(delivered.get("no_overlap", 0)),
            str(delivered.get("generic_overlap_only", 0)), str(delivered.get("overlap_in_trajectory", 0)),
            str(delivered.get("novel_to_trajectory", 0)), str(unavailable)]) + " |")

    for item in matrix["conditions"]:
        actions = item["by_action"]
        if len(actions) > 1:
            row(item["identity_key"], item["condition"], "(all)", item)
        for action, summary in actions.items():
            row(item["identity_key"], item["condition"], action, summary)
    return "\n".join(lines) + "\n"


def _render_block_summary(title: str, pool: str, summary: Mapping[str, Any], matrix: Mapping[str, Any],
                          fill: bool = False) -> list[str]:
    conditions = list(summary["by_condition"])
    limits = sorted({limit for entry in summary["by_condition"].values()
                     for limit in entry.get("agent_seconds_by_limit", {})})
    lines = [f"## {title} (identity `{str(pool)[:8]}`)", "",
             f"Blocks: {summary['blocks_complete']} complete of {summary['blocks_total']} "
             f"({summary['blocks_not_started']} not started; required basis {summary['required_basis']}).", ""]
    header = "| condition | blocks | pass | not pass | " + " | ".join(f"Agent s @ limit {l}" for l in limits) \
        + " | Agent time / limit (pooled) | recorded tokens median (known/null) |"
    lines += [header, "|" + "---|" * (6 + len(limits))]
    for condition, entry in summary["by_condition"].items():
        tokens = entry["recorded_model_tokens"]
        lines.append(f"| {condition} | {entry['n_blocks']} | {entry['pass']} | {entry['not_pass']} | "
                     + " | ".join(_time_cell(entry["agent_seconds_by_limit"].get(l)) for l in limits)
                     + f" | {_time_cell(entry['agent_time_fraction_of_limit'])} | "
                     f"{_fmt(tokens['median_known'], 0)} ({tokens['known']}/{tokens['null']}) |")
    lines += ["", "Paired contrasts over complete blocks (A vs B; descriptive, underpowered):", "",
              "| A | B | blocks | A only pass | B only pass | both pass | both not pass | sign test p | "
              "A faster | B faster | tie (both censored) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for item in summary["paired_contrasts"]:
        time = item["agent_time"]
        lines.append(f"| {item['a']} | {item['b']} | {item['complete_blocks']} | {item['a_only_pass']} | "
                     f"{item['b_only_pass']} | {item['both_pass']} | {item['both_not_pass']} | "
                     f"{_fmt(item['exact_sign_test_two_sided_p'], 3)} | {time['a_faster']} | {time['b_faster']} | "
                     f"{time['tie'] + time['tie_both_censored']} ({time['tie_both_censored']}) |")
    sensitivity = summary["sensitivity"]
    lines += ["", "Sensitivity (pass counts): "
              + "; ".join(f"{name} ({value['blocks']} blocks): "
                          + ", ".join(f"{c} {e['pass']}/{e['n_blocks']}" for c, e in value["by_condition"].items())
                          for name, value in sensitivity.items() if isinstance(value, Mapping)), ""]
    blocks = [b for b in matrix["blocks"] if b["identity"] == pool and (b["required"] is False) == fill]
    lines += ["| task | repeat | limit | complete | " + " | ".join(conditions) + " |",
              "|---|---|---|---|" + "---|" * len(conditions)]
    for block in blocks:
        flag = "yes" if block["complete"] else "no: " + ", ".join(block["incomplete_reasons"])
        if block["split_across_sessions"]:
            flag += " (split across sessions)"
        lines.append(f"| {block['task']} | {block['repeat']} | {_fmt(block['agent_seconds_limit'], 0)} | {flag} | "
                     + " | ".join(_attempt_cell(block["conditions"].get(c)) for c in conditions) + " |")
    return lines + [""]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

class UnsafeOutputError(OSError):
    """The output path is not a plain, singly linked regular file."""


def _write(path: Path, text: str, overwrite: bool) -> None:
    """Write a task-private output 0600; never follow a symlink, never write into a shared inode."""
    flags = (os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
             | getattr(os, "O_NONBLOCK", 0) | (0 if overwrite else os.O_EXCL))
    descriptor = os.open(path, flags, 0o600)
    try:
        info = os.fstat(descriptor)
        if not stat_module.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise UnsafeOutputError(errno.EPERM, "refusing to write to a non-regular or multiply linked file",
                                    str(path))
        os.fchmod(descriptor, 0o600)
        os.ftruncate(descriptor, 0)
        data = memoryview(text.encode("utf-8"))
        while data:
            data = data[os.write(descriptor, data):]
    finally:
        os.close(descriptor)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m collective_context.analysis",
                                     description="Offline descriptive M2-C1 analysis (lexical/observational).")
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("attempt", help="analyze one trial attempt directory")
    one.add_argument("attempt_dir", type=Path)
    many = sub.add_parser("matrix", help="block-aware aggregation of attempts under run roots")
    many.add_argument("run_root", type=Path, nargs="+")
    many.add_argument("--label", help="condition label for attempts without assignment/protocol condition")
    many.add_argument("--allow-mixed", action="store_true",
                      help="report differing model identities as separate rows instead of refusing")
    many.add_argument("--markdown", type=Path, help="write the Markdown tables here")
    rebuild = sub.add_parser("reconstruct", help="rebuild all three views at each consult's history (zero GPU)")
    rebuild.add_argument("attempt_dir", type=Path)
    rebuild.add_argument("--request", type=int, action="append", default=[],
                         help="additional request file index to reconstruct (repeatable)")
    rebuild.add_argument("--budgets", type=Path, help="JSON object of view budgets (default: code defaults)")
    for item in (one, many, rebuild):
        item.add_argument("--k", type=int, default=DEFAULT_K, help="D12 tool calls compared after a consult")
        item.add_argument("--output", type=Path, help="write JSON here instead of stdout")
        item.add_argument("--overwrite", action="store_true", help="replace existing output files")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be a positive integer")
    try:
        markdown = None
        if args.command in ("attempt", "reconstruct"):
            if not args.attempt_dir.is_dir():
                parser.error(f"not a directory: {args.attempt_dir}")
        if args.command == "attempt":
            value = analyze_attempt(args.attempt_dir, k=args.k)
        elif args.command == "reconstruct":
            budgets = None
            if args.budgets is not None:
                budgets = _read_json(args.budgets)
                if not isinstance(budgets, Mapping):
                    parser.error(f"--budgets must be a JSON object: {args.budgets}")
            value = reconstruct_attempt(args.attempt_dir, requests=args.request, budgets=budgets)
        else:
            value = analyze_matrix(args.run_root, k=args.k, label=args.label, allow_mixed=args.allow_mixed)
            markdown = render_markdown(value)
        text = _dump(value)
        if args.output is not None:
            _write(args.output, text, args.overwrite)
        else:
            sys.stdout.write(text)
        if markdown is not None and args.markdown is not None:
            _write(args.markdown, markdown, args.overwrite)
    except (MixedModelProfilesError, AmbiguousConditionError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except FileExistsError as error:
        print(f"error: output exists (use --overwrite): {error.filename}", file=sys.stderr)
        return 2
    except FileNotFoundError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except ValueError as error:  # e.g. invalid --budgets
        print(f"error: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        if isinstance(error, UnsafeOutputError) or error.errno in (errno.ELOOP, errno.EMLINK, errno.ENXIO):
            print(f"error: refusing unsafe output path {error.filename}: {error.strerror}", file=sys.stderr)
            return 2
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
