"""Fail-closed validation for final responses and caller-declared function inputs."""
import json
import math
import re

from .config import Over1MRescueError

_KEYS = frozenset("""
    type required properties additionalProperties enum const items minItems maxItems
    minLength pattern minimum maximum exclusiveMinimum $schema anyOf oneOf nullable title description default examples $comment
""".split())
_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None),
          "integer": int, "number": float}


def _require(ok, message="Invalid or unsupported response schema"):
    if not ok:
        raise Over1MRescueError(message)


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _check_schema(schema, depth=0):
    # Inspect all branches even if an empty answer would never exercise them.
    _require(depth <= 48 and isinstance(schema, dict) and schema.keys() <= _KEYS)
    if "$schema" in schema:
        _require(schema["$schema"] == "https://json-schema.org/draft/2020-12/schema")
    if "type" in schema:
        types = schema["type"]
        types = types if isinstance(types, list) else [types]
        _require(types and all(isinstance(t, str) and t in _TYPES for t in types))
    _require(isinstance(schema.get("nullable", False), bool))
    if "enum" in schema:
        _require(isinstance(schema["enum"], list) and schema["enum"])
    required = schema.get("required", [])
    _require(isinstance(required, list) and all(isinstance(k, str) for k in required))
    props = schema.get("properties", {})
    _require(isinstance(props, dict))
    for sub in props.values():
        _check_schema(sub, depth + 1)
    if "items" in schema:
        _check_schema(schema["items"], depth + 1)
    other = schema.get("additionalProperties", True)
    if not isinstance(other, bool):
        _check_schema(other, depth + 1)
    if "pattern" in schema:
        # Accept only bounded, anchored identifiers. Never execute arbitrary client regexes.
        pattern = schema["pattern"]
        _require(isinstance(pattern, str) and re.fullmatch(
            r"\^[a-zA-Z0-9_-]{0,64}\[(?:0-9|a-z|A-Z)\]\{[1-9][0-9]{0,2}\}\$", pattern))
    for key in ("minItems", "maxItems", "minLength"):
        if key in schema:
            _require(type(schema[key]) is int and schema[key] >= 0)
    for key in ("minimum", "maximum", "exclusiveMinimum"):
        if key in schema:
            _require(_number(schema[key]))
    for key in ("anyOf", "oneOf"):
        if key in schema:
            options = schema[key]
            _require(isinstance(options, list) and options)
            for sub in options:
                _check_schema(sub, depth + 1)


def _equal(a, b):
    # Python considers True == 1, even nested in dictionaries and arrays.
    if _number(a):
        return _number(b) and a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return a == b


def _matches(value, schema):
    if value is None and schema.get("nullable"):
        return True
    if "type" in schema:
        types = schema["type"]
        types = types if isinstance(types, list) else [types]
        if not any(type(value) is _TYPES[t] or (t == "number" and _number(value))
                   or (t == "integer" and type(value) is float and value.is_integer()) for t in types):
            return False
    if "const" in schema and not _equal(value, schema["const"]):
        return False
    if "enum" in schema and not any(_equal(value, x) for x in schema["enum"]):
        return False
    if "anyOf" in schema and not any(_matches(value, sub) for sub in schema["anyOf"]):
        return False
    if "oneOf" in schema and sum(_matches(value, sub) for sub in schema["oneOf"]) != 1:
        return False
    if isinstance(value, dict):
        if any(k not in value for k in schema.get("required", [])):
            return False
        props = schema.get("properties", {})
        for key, item in value.items():
            sub = props.get(key, schema.get("additionalProperties", True))
            if sub is False or (sub is not True and not _matches(item, sub)):
                return False
    elif isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            return False
        if "items" in schema and not all(_matches(item, schema["items"]) for item in value):
            return False
    elif isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            return False
        if "pattern" in schema and not re.fullmatch(schema["pattern"], value):
            return False
    elif _number(value):
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            return False
        return schema.get("minimum", value) <= value <= schema.get("maximum", value)
    return True


def validate_contract(body):
    """Validate declarations before model dispatch. Return the permitted function schemas."""
    fmt = body.get("response_format", {})
    _require(isinstance(fmt, dict) and fmt.get("type", "text") in ("text", "json_object", "json_schema"))
    if fmt.get("type") == "json_schema":
        spec = fmt.get("json_schema")
        _require(isinstance(spec, dict) and isinstance(spec.get("strict", False), bool))
        _check_schema(spec.get("schema"))
    schemas = {}
    tools = body.get("tools", [])
    _require(isinstance(tools, list))
    for tool in tools:
        _require(isinstance(tool, dict) and tool.get("type") == "function")
        fn = tool.get("function")
        _require(isinstance(fn, dict) and isinstance(fn.get("name"), str)
                 and fn["name"].strip() and fn["name"] not in schemas)
        schema = fn.get("parameters", {"type": "object"})
        _check_schema(schema)
        schemas[fn["name"]] = schema
    choice = body.get("tool_choice", "auto")
    if isinstance(choice, dict):
        fn = choice.get("function")
        _require(choice.get("type") == "function" and isinstance(fn, dict)
                 and isinstance(fn.get("name"), str) and fn["name"] in schemas,
                 "Unknown required function")
    else:
        _require(choice in ("none", "auto", "required") and (choice != "required" or schemas),
                 "Invalid tool choice")
    _require(isinstance(body.get("parallel_tool_calls", True), bool), "Invalid tool choice")
    return schemas


def _unique(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "Duplicate JSON member")
    return obj


def parse_json(text):
    try:
        result = json.loads(text, object_pairs_hook=_unique)
        json.dumps(result, allow_nan=False)  # Also rejects overflow, e.g. 1e999.
        return result
    except Over1MRescueError:
        raise
    except (ValueError, TypeError, RecursionError) as exc:
        raise Over1MRescueError("Invalid upstream JSON response") from exc


_THINK = re.compile(r"</?think\s*>", re.I)


def clean_content(message):
    """Remove reasoning spans without exposing a partial span on malformed output."""
    text = message.get("content")
    _require(text is None or isinstance(text, str), "Invalid upstream content")
    if text and _THINK.search(text):
        start = depth = 0
        parts = []
        for match in _THINK.finditer(text):
            if match[0][1] == "/":
                _require(depth, "Unmatched reasoning tag")
                depth -= 1
                start = match.end()
            else:
                if not depth:
                    parts.append(text[start:match.start()])
                depth += 1
        _require(not depth, "Unclosed reasoning tag")
        parts.append(text[start:])
        text = "".join(parts).strip()
        message = dict(message, content=text)
    _require(message.get("tool_calls") or (text and text.strip()), "Empty upstream answer")
    return message


def _determined(item):
    if isinstance(item, dict):
        keys = ("passed", "verdict", "decision", "result", "determination")
        # A reasoning paragraph or check ID cannot stand in for a missing decision.
        values = [item[k] for k in keys if k in item]
        if "check_id" in item and not values:
            return False
        return any(_determined(x) for x in (values or item.values()))
    if isinstance(item, list):
        return any(_determined(x) for x in item)
    if isinstance(item, str):
        return item.strip().casefold() not in {
            "", "null", "unknown", "none", "n/a", "tbd", "pending", "placeholder", "...", "未知", "待定",
            "undetermined", "not determined", "not assessed", "not evaluated", "insufficient evidence"}
    return item is not None


def validate_final(message, body, finish):
    _require(finish != "length", "Truncated upstream answer")
    message = clean_content(message)
    schemas = validate_contract(body)
    calls = message.get("tool_calls") or []
    choice = body.get("tool_choice", "auto")
    if calls:
        _require(choice != "none" and (body.get("parallel_tool_calls", True) or len(calls) == 1),
                 "Unexpected tool calls")
        for call in calls:
            fn = call["function"]
            name = fn["name"]
            _require(name in schemas and (not isinstance(choice, dict) or choice["function"]["name"] == name),
                     "Unauthorized tool call")
            args = parse_json(fn["arguments"])
            _require(isinstance(args, dict) and _matches(args, schemas[name]), "Invalid tool arguments")
    else:
        _require(choice != "required" and not isinstance(choice, dict),
                 "Missing required tool call")
    fmt = body.get("response_format", {})
    kind = fmt.get("type")
    text = (message.get("content") or "").strip()
    if kind in ("json_object", "json_schema") and (not calls or text):
        value = parse_json(text)
        if kind == "json_object":
            _require(isinstance(value, dict), "Expected JSON object")
        else:
            _require(_matches(value, fmt["json_schema"]["schema"]), "Response violates schema")
    elif text.startswith("{") and text.endswith("}") and '"verdict' in text:
        # A natural-language prompt can request verdicts without response_format.
        value = parse_json(text)
    else:
        return message
    if isinstance(value, dict):
        for key in ("verdicts", "verdict", "determinations"):
            if key in value:
                _require(_determined(value[key]), "Missing concrete verdicts")
    return message
