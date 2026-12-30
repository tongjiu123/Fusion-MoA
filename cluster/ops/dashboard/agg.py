#!/usr/bin/env python3
"""Collect local router, gateway and D12 dashboard data."""

import datetime as dt
import hashlib
import http.client
import ipaddress
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from itertools import islice
from pathlib import Path
from urllib.parse import urlsplit

D = os.environ.get('FUSION_DEPLOY_DIR', '/opt/fusion-moa')
ROUTER = os.environ.get('FUSION_ROUTER_LOG', os.path.join(D, 'backup-router.log'))
CACHE_DIR = os.environ.get('FUSION_DASH_CACHE', os.path.join(D, '.dashboard-cache'))
LOCAL = '127.0.0.1'
DEFAULT_EXPERTS = {'D16': 19392, 'D9': 19393, 'D13': 19394}
DEFAULT_SHIMS = {19036: 19391, 19126: 19401, 19046: 19411, 19056: 19421}
MODEL_FIELDS = ('model_label', 'model_id', 'model_root', 'precision', 'max_model_len', 'context_label')
METRICS = (
    'requests', 'panel_events', 'd12_proposal_requests', 'analyst_requests',
    'output_contract_recoveries', 'output_contract_recovery_exhausted',
    'invalid_tool_arguments_blocked',
)
UTC = dt.timezone.utc
TIMESTAMP = '%Y-%m-%dT%H:%M:%SZ'
CHAT_PATHS = {'/chat/completions', '/messages'}
LIFECYCLE = {'start', 'drain_start', 'drain_timeout', 'stopped'}
META_CAP = 30_000
RECENT_TAIL_SCAN = 800
LOCAL_PROBE_MAX_BYTES = 2048
REQUEST_SLICE = 65_536
LARGE_PREFIX_SLICE = 8_192
RESPONSE_TAIL = 8_192
PREFILL_HIT_THRESHOLD = 0.50
PREFILL_REQUEST_LIMIT = 500
MIN_DECODE_SECONDS = Decimal('0.05')
JSON_SPACE = re.compile(r'[ \t\r\n]*')
MESSAGE_ROLE = re.compile(rb'"role"\s*:')
USAGE_TOKEN = re.compile(
    r'"(prompt_tokens|input_tokens|cached_tokens|prompt_cache_hit_tokens|cache_read_input_tokens|'
    r'created_cache_tokens|cache_creation_input_tokens|completion_tokens|output_tokens|reasoning_tokens)"\s*:\s*'
    r'([0-9]+)(?=\s*[,}\]]|\s*$)')
USAGE_ALIASES = {
    'prompt_cache_hit_tokens': 'cached_tokens',
    'cache_read_input_tokens': 'cached_tokens',
    'cache_creation_input_tokens': 'created_cache_tokens',
}
USAGE_IMAGE = re.compile(r'"multimodal_tokens"\s*:\s*\{[^{}]*"image"\s*:\s*'
                         r'([0-9]+)(?=\s*[,}\]]|\s*$)')
FINISH_REASON = re.compile(r'"(finish_reason|stop_reason)"\s*:\s*"([^"\\]+)"')
SECOND_PREFIX = re.compile(r'^\d{6}-')
LOG_TIME = re.compile(r'^\{\s*"t"\s*:\s*"([^"\\]+)"')
EXTERNAL_DESCRIPTION = '抓包记录对外 HTTP 200/400；by_status 为路由内部状态，含 429/502/504/500 等排障码。'


def parse_t(value):
    if not isinstance(value, str) or 'T' not in value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(value[:-1] + '+00:00' if value.endswith('Z') else value)
        return parsed.astimezone(UTC) if parsed.tzinfo else None
    except (ValueError, OverflowError):
        return None


def utc_now():
    return dt.datetime.now(UTC).strftime(TIMESTAMP)


def as_dict(value):
    return value if isinstance(value, dict) else {}


def number(value):
    if type(value) in (int, float) and 0 <= value < math.inf:
        return value
    return None


def integer(value):
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) < 20:
        return int(value)
    value = number(value)
    return int(value) if value is not None else None


def json_object(value):
    try:
        return as_dict(json.loads(value))
    except (ValueError, UnicodeError):
        return {}


def days_in(lo, hi):
    for offset in range((hi.date() - lo.date()).days + 1):
        yield lo.date() + dt.timedelta(days=offset)


def chat_path(value):
    if not isinstance(value, str):
        return False
    path = value.split('?', 1)[0]
    if path.startswith('/v1/'):
        path = path[3:]
    return path in CHAT_PATHS


def read_json(path):
    try:
        return json_object(path.read_bytes())
    except OSError:
        return {}


def write_json_atomic(path, data):
    """A failed cache write must never interrupt a live or historical response."""
    temporary = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=path.name + '.', delete=False) as output:
            temporary = Path(output.name)
            json.dump(data, output, ensure_ascii=False, separators=(',', ':'))
        temporary.replace(path)
    except OSError:
        pass
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def router_config_path():
    return Path(os.environ.get('FUSION_ROUTER_CONFIG', os.path.join(D, 'backup_router.json')))


def infer_machine(peer):
    return peer.rsplit('-', 1)[0] if isinstance(peer, str) else None


def natural_key(value):
    return tuple((0, int(part)) if part.isdecimal() else (1, part.casefold())
                 for part in re.split(r'([0-9]+)', value))


def sort_machines(machines):
    return sorted(set(machines), key=natural_key)


def sort_peers(peers, machine_order):
    rank = {machine: index for index, machine in enumerate(machine_order)}
    return sorted(peers, key=lambda p: (rank.get(p['machine'], len(rank)),
                                        natural_key(p['name']), p['name']))


def safe_port(value):
    port = integer(value) if type(value) in (int, str) else None
    return port if port is not None and 1 <= port <= 65535 else None


def normalize_host(value):
    if not isinstance(value, str) or not value:
        return None
    if value.lower() == 'localhost':
        return LOCAL
    try:
        ip = ipaddress.ip_address(value)
        return LOCAL if ip.is_loopback else str(ip)
    except ValueError:
        return value.lower() if re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9.-]*', value) else None


def url_address(url):
    try:
        target = urlsplit(url) if isinstance(url, str) else None
        if target and target.scheme == 'http':
            port = target.port if target.port is not None else 80
            return normalize_host(target.hostname), safe_port(port)
    except ValueError:
        pass
    return None, None


def http_base(host, port):
    return 'http://%s:%d' % ('[' + host + ']' if ':' in host else host, port)


def discover_topology(cache_only=False):
    """Read peer endpoints from the same configuration as the router.

    Keep only display and probe fields. Never return the router config or keys.
    """
    router = read_json(router_config_path())
    fusion = as_dict(router.get('fusion'))
    port = safe_port(str(router.get('listen')).rsplit(':', 1)[-1]) or 18043
    peers, bridges = [], {}
    for row in fusion.get('peers') or []:
        name = row.get('name')
        host, gateway_port = url_address(row.get('openai_base') or fusion.get('openai_base'))
        if not isinstance(name, str) or not name or not host or not gateway_port:
            continue
        engine_host, engine_port = url_address(row.get('metrics_url'))
        bridge, bridge_port = url_address(row.get('anthropic_base') or fusion.get('anthropic_base'))
        if bridge and bridge_port:
            bridges[bridge, bridge_port] = {'name': 'Claude', 'host': bridge,
                                            'port': bridge_port, 'machine': bridge}
        shim = safe_port(row.get('shim_port', DEFAULT_SHIMS.get(gateway_port)))
        log = 'd12-requests.jsonl' if shim == 19391 else 'd12-requests-%d.jsonl' % shim if shim else None
        peers.append({'name': name, 'machine': str(row.get('machine') or infer_machine(name)),
                      'gateway_host': host, 'gateway_port': gateway_port, 'gateway_side': host,
                      'engine_host': engine_host, 'engine_port': engine_port, 'shim_port': shim,
                      'shim_log': log, 'active_in_config': True,
                      'drain_file': row.get('drain_file') or 'DRAIN-' + name,
                      'config_model': row.get('config_model')})
    # Optional expert endpoints, for example {"D16":"http://127.0.0.1:19392"}.
    experts = defaultdict(dict)
    configured = os.environ.get('FUSION_DASH_EXPERTS_JSON')
    urls = (json.loads(configured) if configured else
            {name: http_base(LOCAL, p) for name, p in DEFAULT_EXPERTS.items()})
    for name, url in urls.items():
        host, expert_port = url_address(url)
        if host and expert_port:
            experts[host][name] = {'host': host, 'port': expert_port}
    machines = sort_machines(peer['machine'] for peer in peers)
    return {'source': 'router', 'router_port': port, 'peers': sort_peers(peers, machines),
            'machines': machines, 'experts': dict(experts), 'bridges': list(bridges.values())}


def command_output(argv):
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=2, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None


def process_status(pattern):
    result = command_output(['pgrep', '-f', pattern])
    if result is None or result.returncode not in (0, 1):
        return {'ok': None, 'pids': [], 'err': '无法查询进程'}
    pids = [int(pid) for pid in result.stdout.splitlines() if pid.isdecimal()]
    return {'ok': bool(pids), 'pids': pids}


def listener_count(port=18043):
    result = command_output(['ss', '-ltn', 'sport = :%d' % port])
    if result is None or result.returncode != 0:
        return None
    return sum(line.lstrip().startswith('LISTEN') for line in result.stdout.splitlines())


def disk_status():
    try:
        total, used, free = shutil.disk_usage(D)
    except OSError:
        return {'total': None, 'used': None, 'free': None, 'used_percent': None,
                'err': '无法读取部署目录'}
    return {'total': total, 'used': used, 'free': free,
            'used_percent': round(used * 100 / total, 1) if total else None}


def router_headers():
    config = read_json(router_config_path())
    keys = config.get('api_keys') or ([config['api_key']] if config.get('api_key') else [])
    if isinstance(keys, (list, tuple)):
        for key in keys:
            if isinstance(key, str) and key.strip():
                return {'Authorization': 'Bearer ' + key.strip()}
    return {}


def probe_http(url, timeout=2.5, parse_json=False, headers=None):
    """Probe HTTP targets directly, without proxy or redirect handling."""
    target = urlsplit(url)
    conn = http.client.HTTPConnection(target.hostname, target.port, timeout=timeout)
    try:
        conn.request('GET', target.path, headers=headers or {})
        reply = conn.getresponse()
        ok = 200 <= reply.status < 300
        body = json_object(reply.read(256 * 1024)) if ok and parse_json else {}
        err = 'HTTP %d' % reply.status if not ok else None
        if ok and parse_json and not body:
            err = '无有效 JSON'
        return {'ok': ok and not err, 'status': reply.status, 'err': err, 'data': body}
    except (TimeoutError, socket.timeout):
        return {'ok': False, 'status': None, 'err': '超时', 'data': {}}
    except (OSError, ValueError, http.client.HTTPException):
        return {'ok': False, 'status': None, 'err': '无法连接', 'data': {}}
    finally:
        conn.close()


def endpoint(result, url):
    return {**{key: result[key] for key in ('ok', 'status', 'err')}, 'url': url}


def model_text(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


def describe_model(models_data, executor_model=None, config_model=None):
    models = as_dict(models_data).get('data')
    model = as_dict(models[0]) if isinstance(models, list) and models else {}
    model_id = model_text(model.get('id')) or model_text(executor_model) or model_text(config_model)
    root = (model_text(model.get('root')) or '').rstrip('/').rsplit('/', 1)[-1] or None
    raw_len = model.get('max_model_len')
    length = (integer(raw_len) or None) if type(raw_len) in (int, str) else None
    context = None
    if length:
        if 950_000 <= length <= 1_100_000:
            context = '1M'
        elif 1_900_000 <= length <= 2_200_000:
            context = '2M'
        elif length >= 1_000_000:
            context = '%gM' % round(length / 1_000_000, 1)
        elif length >= 1024:
            context = '%dK' % (length // 1000 if length % 1000 == 0 else round(length / 1024))

    precision = None
    if root or model_id:
        tokens = ('%s %s %s' % (root or '', model_id or '', model_text(executor_model) or '')).lower()
        precision = next((value for value in
                          ('W4A8', 'W4A16', 'INT4', 'FP4', 'AWQ', 'GPTQ', 'FP8', 'W8A8', 'INT8', 'BF16', 'FP16')
                          if value.lower() in tokens), '未知')
    label = root or model_id
    if label:
        normalized = label.lower()
        if re.search(r'qwen[-_.]?4[-_.]?35b[-_.]?a3b', normalized):
            label = 'Qwen4-35B-A3B'
        elif re.search(r'qwen[-_.]?3\.?8[-_.]?27b|qwen38.*(?:27b|flash[-_.]?next)', normalized):
            label = 'Qwen3.8-27B'
        else:
            short = re.sub(r'[-_.](?:w4a8|w4a16|w8a8|int4|int8|nvfp4|fp4|fp8|bf16|fp16|awq|gptq|'
                           r'metax(?:[0-9]+[a-z]?)?|mm|[0-9]+m)(?=$|[-_.])', '', label, flags=re.I)
            label = short.rstrip('-_.') or label
    return {'model_id': model_id, 'model_root': root, 'max_model_len': length, 'context_label': context,
            'precision': precision, 'model_label': label}


def engine_headers():
    try:
        key = Path(os.environ['FUSION_DASH_ENGINE_KEY_FILE']).read_text(encoding='utf-8').strip()
    except (OSError, UnicodeError, KeyError):
        return {}
    return {'Authorization': 'Bearer ' + key} if key else {}


def probe_models(url, headers):
    result = probe_http(url, parse_json=True, headers=headers)
    if headers and result['status'] in (401, 403):
        result = probe_http(url, parse_json=True)
    return result


def model_cache_path():
    return Path(CACHE_DIR, '.peer-model-meta.json')


def merge_model_cache(model, cached):
    if not cached or (model['model_id'] and model['model_id'] != cached.get('model_id')):
        return model
    return {field: (model[field] if model[field] not in (None, '未知') else
                    cached.get(field) or model[field]) for field in MODEL_FIELDS}


def peer_live(row, probes, cached):
    base = http_base(row['gateway_host'], row['gateway_port'])
    health = probes['gateway', base + '/health'].result()
    metrics = probes['gateway', base + '/metrics'].result()
    health_data = health['data']
    admission = as_dict(health_data.get('admission'))

    def field(key, default=None):
        value = health_data.get(key)
        return admission.get(key, default) if value is None else value

    def limit(key, default):
        value = integer(field(key))
        return default if value is None else value

    executor = model_text(health_data.get('executor_model'))
    engine = {'ok': False, 'status': None, 'err': '未发现主引擎地址', 'url': None}
    models = {}
    if row['engine_host'] and row['engine_port']:
        engine_base = http_base(row['engine_host'], row['engine_port'])
        engine_url = engine_base + '/health'
        result = probes['engine', engine_url].result()
        engine = endpoint(result, engine_url)
        engine['ok'] = result['status'] == 200
        if not engine['ok'] and engine['err'] is None:
            engine['err'] = 'HTTP %s' % result['status']
        models = probes['models', engine_base + '/v1/models'].result()['data']
    model = describe_model(models, executor, row['config_model'])
    if not as_dict(models).get('data'):
        model = merge_model_cache(model, cached)
    return {
        **{key: row[key] for key in ('name', 'machine', 'gateway_side', 'shim_port', 'shim_log', 'active_in_config')},
        **model, 'executor_model': executor,
        'gateway_url': base, 'ok': health['ok'], 'health_status': health['status'],
        'metrics_status': metrics['status'], 'metrics_err': metrics['err'], 'err': health['err'],
        'active': integer(field('active_requests')), 'max_active': limit('max_active_requests', 24),
        'queued': integer(field('queued_requests')), 'max_queued': limit('max_queued_requests', 32),
        'maintenance': field('maintenance'), 'drained': (Path(D) / row['drain_file']).is_file(),
        'engine': engine,
        **{key: integer(metrics['data'].get(key)) for key in METRICS},
    }


def live_snapshot():
    topology = discover_topology()
    inventory = topology['peers']
    router_port = topology['router_port']
    base_router = http_base(LOCAL, router_port) + '/v1/models'
    headers = engine_headers()
    cached = read_json(model_cache_path())
    marker_names = sorted({x.name for pattern in ('DRAIN-*', 'MAINTENANCE*')
                           for x in Path(D).glob(pattern) if x.is_file()})
    with ThreadPoolExecutor(max_workers=min(80, max(32, len(inventory) * 4 + 16))) as pool:
        probes = {}

        def submit(kind, url, fn=probe_http, *args, **kwargs):
            if (kind, url) not in probes:
                probes[kind, url] = pool.submit(fn, url, *args, **kwargs)
            return probes[kind, url]

        for peer in inventory:
            base = http_base(peer['gateway_host'], peer['gateway_port'])
            for path in ('/health', '/metrics'):
                submit('gateway', base + path, parse_json=True)
            if peer['engine_host'] and peer['engine_port']:
                base = http_base(peer['engine_host'], peer['engine_port'])
                submit('engine', base + '/health')
                submit('models', base + '/v1/models', probe_models, headers)
        expert_specs = [{'machine': side, 'name': cell, **address}
                        for side, cells in topology['experts'].items() for cell, address in cells.items()]
        services = []
        for specs, bridge in ((expert_specs, False), (topology['bridges'], True)):
            for spec in specs:
                url = (http_base(spec['host'], spec['port'])
                       + ('/health/liveliness' if bridge else '/health'))
                services.append((spec, bridge, url, submit('service', url, timeout=2 if bridge else 2.5)))
        router = pool.submit(probe_http, base_router, headers=router_headers())
        listeners = pool.submit(listener_count, router_port)
        disk = pool.submit(disk_status)
        router_pids = pool.submit(process_status, '[b]ackup_router\\.py')
        prober = pool.submit(process_status, '[r]emote_engine_prober\\.py')
        watchdog = pool.submit(process_status, '[s]upervise\\.sh')
        peers = [peer_live(row, probes, as_dict(cached.get(row['name']))) for row in inventory]
        drains = sorted({name for name in marker_names if name.startswith('DRAIN-')} |
                        {Path(row['drain_file']).name for row, peer in zip(inventory, peers) if peer['drained']})
        experts, bridges = [], []
        for spec, bridge, url, future in services:
            machine, name = spec['machine'], spec['name']
            row = {'machine': machine, 'name': name, **endpoint(future.result(), url)}
            (bridges if bridge else experts).append(row)
        infra = {
            'router': {**endpoint(router.result(), base_router), 'listeners': listeners.result(),
                       'pids': router_pids.result()['pids'], 'port': router_port},
            'router_port': router_port,
            'remote_engine_prober': prober.result(), 'supervise': watchdog.result(),
            'disk': disk.result(), 'drain_files': drains,
            'maintenance_files': [name for name in marker_names if name.startswith('MAINTENANCE')],
        }
    now = utc_now()
    for row, peer in zip(inventory, peers):
        cached[peer['name']] = {**{field: peer[field] for field in MODEL_FIELDS}, 'updated_at': now,
                                **{key: row[key] for key in ('machine', 'gateway_host', 'gateway_side',
                                                             'shim_port', 'shim_log', 'engine_port', 'config_model')}}
    write_json_atomic(model_cache_path(), cached)
    summary = {
        'total_peers': len(peers), 'total_machines': len(topology['machines']), 'total_experts': len(experts),
        'model_counts': dict(Counter(peer['model_label'] or '未知' for peer in peers)),
        'total_active': sum(peer['active'] or 0 for peer in peers),
        'total_max_active': sum(peer['max_active'] for peer in peers),
        'total_queued': sum(peer['queued'] or 0 for peer in peers),
        'total_max_queued': sum(peer['max_queued'] for peer in peers),
        'healthy_gateways': sum(peer['ok'] for peer in peers),
        'healthy_engines': sum(peer['engine']['ok'] for peer in peers),
        'measured_gateways': sum(peer['active'] is not None and peer['queued'] is not None for peer in peers),
        'drain_files': drains,
    }
    return {'ok': True, 'server_now': now, 'summary': summary, 'peers': peers,
            'experts': experts, 'bridges': bridges, 'infra': infra,
            'topology': topology, 'machines': topology['machines']}


def load_d12(path, lo, hi):
    """Count shim completions in the window, pairing each with at most one start."""
    starts, out = {}, []
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            for line in f:
                row = json_object(line)
                seq = row.get('seq')
                if not isinstance(seq, (int, str)):
                    continue
                event = row.get('event')
                if event == 'start':
                    starts[seq] = row
                if event != 'end':
                    continue
                start = starts.pop(seq, {})
                stamp = parse_t(row.get('t'))
                if stamp is None or not lo <= stamp <= hi:
                    continue
                joined = parse_t(start.get('t'))
                dur = (stamp - joined).total_seconds() if joined else None
                if dur is not None and (dur < 0 or dur > 14400):
                    dur = None
                usage = as_dict(row.get('usage'))
                pd = as_dict(usage.get('prompt_tokens_details'))
                cd = as_dict(usage.get('completion_tokens_details'))
                mm = as_dict(pd.get('multimodal_tokens'))
                status = integer(row.get('status'))
                overflow = row.get('overflow')
                rejected = as_dict(overflow).get('action') == 'reject' or (
                    overflow is True and status == 400 and not row.get('clamped'))
                out.append({
                    't': stamp, 'dur': dur, 'status': status,
                    'overflow': bool(overflow), 'overflow_rejected': rejected, 'clamped': row.get('clamped'),
                    'prompt': integer(usage.get('prompt_tokens')) or 0,
                    'completion': integer(usage.get('completion_tokens')) or 0,
                    'cached': integer(pd.get('cached_tokens')) or 0,
                    'image': integer(mm.get('image')) or 0,
                    'reasoning': integer(cd.get('reasoning_tokens')) or 0,
                    'stream': start.get('stream'), 'bytes': start.get('bytes'),
                    'tools': start.get('tools'), 'messages': start.get('messages'),
                })
    except OSError:
        return out, '无法读取 %s' % path
    return out, None


def load_shims(lo, hi, notes, topology, cached, observed):
    shims = {}
    for peer in topology['peers']:
        if peer['gateway_host'] != LOCAL or not peer['shim_log']:
            continue
        name = peer['name']
        shims[name], error = load_d12(Path(D, peer['shim_log']), lo, hi)
        if error:
            notes.append('%s：%s' % (name, error))
    return shims


def peer_loads(row):
    return {name: load for name, load in as_dict(row.get('peer_loads')).items()
            if number(load) is not None}


def load_router(lo, hi):
    rows, events = [], []
    try:
        with open(ROUTER, encoding='utf-8', errors='replace') as f:
            for line in f:
                row = json_object(line)
                stamp = parse_t(row.get('t'))
                if stamp is None or not lo <= stamp <= hi:
                    continue
                event = row.get('event')
                if isinstance(event, str) and event in LIFECYCLE:
                    fields = {key: row[key] for key in ('listen', 'signal', 'grace', 'drain_grace')
                              if key in row}
                    events.append({'t': row['t'], 'event': event, **fields})
                if not chat_path(row.get('path')) or integer(row.get('status')) is None:
                    continue
                rows.append({'t': stamp, 'peer': row.get('peer'), 'status': integer(row.get('status')),
                             'model': row.get('model'), 'stream': row.get('stream'),
                             'seconds': number(row.get('seconds')), 'note': row.get('note'),
                             'peer_loads': peer_loads(row)})
    except OSError:
        return rows, events, '无法读取 %s' % ROUTER
    return rows, events, None


def source_digest(data):
    return hashlib.sha256(data).hexdigest()[:16]


def message_prefix(body, messages):
    parts = [('system', body['system'])] if 'system' in body else []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get('role')
        parts.append((role, message.get('content')))
        if role not in ('system', 'developer'):
            break
    return parts


def canonical_prefix(parts):
    return json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def partial_messages(text, start, decode):
    pos = JSON_SPACE.match(text, start + 1).end()
    while text[pos:pos + 1] != ']':
        message, end = decode(text, pos)
        yield message
        pos = JSON_SPACE.match(text, end).end()
        if text[pos:pos + 1] == ']':
            return
        if text[pos:pos + 1] != ',':
            raise ValueError('incomplete messages array')
        pos = JSON_SPACE.match(text, pos + 1).end()


def large_source_key(data):
    # Recover complete leading turns when the rest of the request is outside the read limit.
    text = data.decode('utf-8', errors='ignore')
    decode = json.JSONDecoder().raw_decode
    body = {}
    pos = JSON_SPACE.match(text).end()
    if text[pos:pos + 1] != '{':
        return None
    while text[pos:pos + 1] in ('{', ','):
        key_start = JSON_SPACE.match(text, pos + 1).end()
        try:
            key, end = decode(text, key_start)
        except ValueError:
            break
        colon = JSON_SPACE.match(text, end).end()
        if text[colon:colon + 1] != ':':
            break
        start = JSON_SPACE.match(text, colon + 1).end()
        try:
            value, end = decode(text, start)
        except ValueError:
            if key == 'messages' and text[start:start + 1] == '[':
                try:
                    parts = message_prefix(body, partial_messages(text, start, decode))
                except ValueError:
                    prefix = text[key_start:key_start + LARGE_PREFIX_SLICE].encode('utf-8')[:LARGE_PREFIX_SLICE]
                    return source_digest(canonical_prefix(message_prefix(body, ())) + prefix)
                return source_digest(canonical_prefix(parts)[:REQUEST_SLICE])
            if key == 'system' and 'messages' not in body:
                prefix = text[key_start:key_start + LARGE_PREFIX_SLICE].encode('utf-8')[:LARGE_PREFIX_SLICE]
                return source_digest(prefix)
            break
        if key in ('system', 'messages'):
            body[key] = value
        pos = JSON_SPACE.match(text, end).end()
    messages = body.get('messages')
    if isinstance(messages, list):
        return source_digest(canonical_prefix(message_prefix(body, messages))[:REQUEST_SLICE])
    return None


def load_capture_request(prefix):
    hint, is_multi_turn = None, None
    try:
        with open(prefix + '.request.json', 'rb') as f:
            data = f.read(REQUEST_SLICE)
            large = os.fstat(f.fileno()).st_size > REQUEST_SLICE
        if large:
            hint = sum(1 for _ in MESSAGE_ROLE.finditer(data))
            is_multi_turn = True
            return large_source_key(data), hint, is_multi_turn
        body = json_object(data)
        messages = body.get('messages')
        if isinstance(messages, list):
            hint = len(messages)
            is_multi_turn = hint > 2
            encoded = canonical_prefix(message_prefix(body, messages))
            return source_digest(encoded[:REQUEST_SLICE]), hint, is_multi_turn
    except (OSError, ValueError, RecursionError):
        pass
    return None, hint, is_multi_turn


def load_capture_usage(prefix):
    try:
        with open(prefix + '.response.http', 'rb') as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - RESPONSE_TAIL))
            tail = f.read(RESPONSE_TAIL).decode('utf-8', errors='ignore')
    except OSError:
        tail = ''

    tokens = {}
    for match in USAGE_TOKEN.finditer(tail):
        key, value = match.groups()
        if len(value) < 20:
            tokens[USAGE_ALIASES.get(key, key)] = int(value)
    image = None
    for match in USAGE_IMAGE.finditer(tail):
        if len(match[1]) < 20:
            image = int(match[1])
    reasons = dict(match.groups() for match in FINISH_REASON.finditer(tail))
    prompt = tokens.get('prompt_tokens', tokens.get('input_tokens'))
    has_usage = prompt is not None and prompt > 0
    return {
        'prompt_tokens': prompt, 'cached_tokens': tokens.get('cached_tokens', 0 if has_usage else None),
        'created_cache_tokens': tokens.get('created_cache_tokens'),
        'completion_tokens': tokens.get('completion_tokens', tokens.get('output_tokens')),
        'reasoning_tokens': tokens.get('reasoning_tokens'), 'image_tokens': image,
        'finish_reason': reasons.get('finish_reason', reasons.get('stop_reason')), 'has_usage': has_usage,
    }


def extract_meta_usage(meta_row):
    usage = as_dict(meta_row.get('usage'))
    prompt_details = as_dict(usage.get('prompt_tokens_details'))
    completion_details = as_dict(usage.get('completion_tokens_details'))
    image_details = as_dict(prompt_details.get('multimodal_tokens'))

    def token(*values):
        for value in values:
            count = integer(value)
            if count is not None:
                return count
        return None

    prompt = token(usage.get('prompt_tokens'), usage.get('input_tokens'))
    reasons = (meta_row.get('finish_reason'), meta_row.get('stop_reason'), usage.get('stop_reason'))
    finish_reason = next((reason for reason in reasons if isinstance(reason, str) and reason.strip()), None)
    return {
        'prompt_tokens': prompt,
        'cached_tokens': token(prompt_details.get('cached_tokens'), usage.get('cached_tokens'),
                               usage.get('prompt_cache_hit_tokens'), usage.get('cache_read_input_tokens')),
        'created_cache_tokens': token(prompt_details.get('created_cache_tokens'),
                                      usage.get('created_cache_tokens'), usage.get('cache_creation_input_tokens')),
        'completion_tokens': token(usage.get('completion_tokens'), usage.get('output_tokens')),
        'reasoning_tokens': integer(completion_details.get('reasoning_tokens')),
        'image_tokens': integer(image_details.get('image')),
        'finish_reason': finish_reason, 'has_usage': prompt is not None and prompt > 0,
    }


def load_captures_meta(lo, hi):
    captures, _, notes = load_captures_for_window(lo, hi)
    return captures, notes


def load_captures_for_window(lo, hi):
    """Return full-window captures or a separate recent sample when the cap is exceeded."""
    root = Path(D, 'captures', 'backup-router')
    paths, notes = [], []
    for day in days_in(lo, hi):
        earliest = (lo.strftime('%H%M%S') if day == lo.date() else '000000') + '-'
        latest = (hi.strftime('%H%M%S') if day == hi.date() else '235959') + '-'
        try:
            with os.scandir(root / day.isoformat()) as entries:
                for entry in entries:
                    name = entry.name
                    if (earliest <= name[:7] <= latest and name.endswith('.meta.json')
                            and SECOND_PREFIX.match(name) and entry.is_file()):
                        paths.append((day, entry.path, name))
        except FileNotFoundError:
            continue
        except OSError:
            notes.append('无法读取 %s 路由抓包目录' % day)
    total_candidates = len(paths)
    capped = total_candidates > META_CAP
    if capped:
        notes.append('抓包元数据共 %s 份（超过 %s 上限），已跳过全窗 TTFT、亲和、Prefill 汇总和对外状态，'
                     '近期明细表仍展示最新抽样；如需全窗统计请缩短窗口。'
                     % (format(total_candidates, ','), format(META_CAP, ',')))
    if not paths:
        notes.append('窗口内没有路由抓包元数据')
    paths.sort(key=lambda entry: (entry[0], entry[2]))
    rows, skipped = _load_capture_batch(paths[-RECENT_TAIL_SCAN:] if capped else paths, lo, hi)
    if skipped:
        notes.append('跳过 %d 份不可读取或未写完的路由抓包元数据' % skipped)
    return ([], rows, notes) if capped else (rows, None, notes)


def _load_capture_batch(path_entries, lo, hi):
    rows = []
    skipped, prefixes = 0, []
    for day, path, name in path_entries:
        try:
            with open(path, encoding='utf-8') as f:
                row = json_object(f.read())
        except (OSError, UnicodeError):
            row = {}
        if not row:
            skipped += 1
            continue
        if 'path' in row and not chat_path(row['path']):
            continue
        stamp = parse_t(row.get('received')) or parse_t(row.get('t'))
        if stamp is None:
            stamp = parse_t('%sT%s:%s:%sZ' % (day, name[:2], name[2:4], name[4:6]))
        if stamp is None or not lo <= stamp <= hi:
            continue
        prefixes.append(path[:-len('.meta.json')])
        model, stream, peer = row.get('model'), row.get('stream'), row.get('fusion_peer')
        kv_usage = number(as_dict(row.get('peer_kv_usage')).get(peer)) if isinstance(peer, str) else None
        rows.append({**extract_meta_usage(row),
                     't': stamp, 'id': str(row.get('id') or name[:-len('.meta.json')]),
                     'model': model if isinstance(model, str) else None,
                     'stream': stream if isinstance(stream, bool) else None,
                     'peer': peer, 'status': integer(row.get('status')),
                     'peer_kv_usage': round(float(kv_usage), 4) if kv_usage is not None and kv_usage <= 1 else None,
                     'first_data_seconds': number(row.get('first_data_seconds')),
                     'total_seconds': number(row.get('total_seconds')),
                     'affinity': row.get('affinity'), 'request_bytes': integer(row.get('request_bytes')),
                     'client': row.get('client'), 'note': row.get('note'), 'peer_loads': peer_loads(row)})
    if prefixes:
        with ThreadPoolExecutor(max_workers=16) as pool:
            companions = [(pool.submit(load_capture_request, prefix),
                           None if row['has_usage'] and row['finish_reason']
                           else pool.submit(load_capture_usage, prefix))
                          for row, prefix in zip(rows, prefixes)]
            for row, (request, response) in zip(rows, companions):
                row['source_key'], row['msg_count_hint'], row['is_multi_turn'] = request.result()
                if response is not None:
                    row.update({key: value for key, value in response.result().items() if row[key] is None})
                row['has_usage'] = bool(row['prompt_tokens'])
                if row['has_usage'] and row['cached_tokens'] is None:
                    row['cached_tokens'] = 0
    return rows, skipped


def pct(values, fraction):
    if not values:
        return None
    return values[min(len(values) - 1, int(len(values) * fraction))]


def distribution(values, **fractions):
    ordered = sorted(value for value in values if value is not None)
    return {**{name: pct(ordered, fraction) for name, fraction in fractions.items()},
            'max': ordered[-1] if ordered else None, 'n': len(ordered)}


def rate(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def load_analysts(lo, hi, topology=None):
    topology = topology if topology is not None else discover_topology(cache_only=True)
    experts_by_side = topology.get('experts')
    expert_ports = {}
    if experts_by_side:
        for side in sort_machines(experts_by_side):
            for cell, endpoint in experts_by_side[side].items():
                expert_ports.setdefault(cell, endpoint['port'])
    else:
        expert_ports = DEFAULT_EXPERTS
    names = [cell for cell in DEFAULT_EXPERTS if cell in expert_ports]
    names.extend(sorted(expert_ports.keys() - DEFAULT_EXPERTS.keys(), key=natural_key))
    groups = {name: {'count': 0, 'ok_count': 0, 'length_trunc_count': 0, 'probe_count': 0,
                     'prompt_tokens': 0, 'cached_tokens': 0, 'elapsed': []}
              for name in ('d12_memo', *names)}
    ports = {port: name for name, port in expert_ports.items()}
    d12_ports = set(DEFAULT_SHIMS.values())
    d12_ports.update(peer[key] for peer in topology['peers'] for key in ('shim_port', 'engine_port')
                     if peer.get(key))
    for path in Path(D).glob('d12-requests-*.jsonl'):
        port = safe_port(path.stem.rsplit('-', 1)[-1])
        if port and path.is_file():
            d12_ports.add(port)
    notes = []
    found = False
    for day in days_in(lo, hi):
        path = Path(D, 'captures', 'gateway', day.isoformat(), 'analysts.jsonl')
        try:
            with path.open(encoding='utf-8', errors='replace') as f:
                found = True
                for line in f:
                    match = LOG_TIME.match(line)
                    if match:
                        stamp = parse_t(match[1])
                        if not stamp or not lo <= stamp <= hi:
                            continue
                    row = json_object(line)
                    stamp = parse_t(row.get('t'))
                    if not stamp or not lo <= stamp <= hi:
                        continue
                    try:
                        url = urlsplit(str(row.get('url') or ''))
                        name = ports.get(url.port)
                    except ValueError:
                        continue
                    tagged_d12 = any(re.match(r'^d12(?:$|[-_\s])', str(row.get(key, '')).strip(), re.I)
                                     for key in ('role', 'cell'))
                    if tagged_d12 or (name is None and url.port in d12_ports):
                        name = 'd12_memo'
                    if name is None:
                        continue
                    group = groups[name]
                    response = as_dict(row.get('response'))
                    usage = as_dict(response.get('usage') or row.get('usage'))
                    pt = integer(usage.get('prompt_tokens', row.get('pt')))
                    ct = integer(usage.get('completion_tokens', row.get('ct')))
                    if name == 'd12_memo' and pt is not None and ct is not None and pt <= 200 and ct <= 20:
                        group['probe_count'] += 1
                        continue
                    group['count'] += 1
                    group['ok_count'] += integer(row.get('status')) == 200
                    choices = response.get('choices') or []
                    length = isinstance(choices, list) and any(
                        as_dict(choice).get('finish_reason') == 'length' for choice in choices)
                    group['length_trunc_count'] += length or row.get('finish_reason', row.get('finish')) == 'length'
                    group['elapsed'].append(number(row.get('elapsed_seconds', row.get('elapsed'))))
                    details = as_dict(usage.get('prompt_tokens_details'))
                    group['prompt_tokens'] += pt or 0
                    group['cached_tokens'] += integer(details.get('cached_tokens', row.get('cached_tokens'))) or 0
        except FileNotFoundError:
            continue
        except OSError:
            notes.append('无法读取 %s 的会诊日志' % day)
    if not found:
        notes.append('窗口涉及的日期没有会诊日志')
    for group in groups.values():
        group['elapsed'] = distribution(group['elapsed'], p50=.5, p90=.9)
        group['cache_hit_rate'] = rate(group['cached_tokens'], group['prompt_tokens'])
    return {**groups, 'probe_count': groups['d12_memo']['probe_count']}, notes, names


def tally(rows, key):
    counts = Counter('null' if row.get(key) is None else str(row[key]) for row in rows)
    return dict(counts.most_common())


def is_local_probe(row):
    request_bytes = row.get('request_bytes')
    return row.get('client') == LOCAL and (request_bytes is None or request_bytes <= LOCAL_PROBE_MAX_BYTES)


def classify_prefill(captures):
    samples = sorted((row for row in captures
                      if row['status'] == 200 and not is_local_probe(row) and row.get('has_usage')),
                     key=lambda row: row['t'])
    source_counts = Counter(row['source_key'] for row in samples if row.get('source_key'))
    classifications, last_seen_by_source = {}, {}
    for row in samples:
        source = row.get('source_key')
        previous = last_seen_by_source.get(source) if source else None
        source_seq, prev_peer, gap = None, None, None
        if source:
            source_seq = 1
            if previous is not None:
                prev_time, prev_peer, prev_seq = previous
                source_seq = prev_seq + 1
                gap = (row['t'] - prev_time).total_seconds()
            last_seen_by_source[source] = (row['t'], row['peer'], source_seq)
        source_total = source_counts[source]
        affinity = row.get('affinity')
        if previous is not None:
            eligibility = 'same_source_followup'
        elif affinity in ('kept', 'moved'):
            eligibility = 'router_affinity'
        elif source_total >= 2:
            eligibility = 'same_source_seed'
        elif row.get('is_multi_turn'):
            eligibility = 'multi_turn_first_seen'
        else:
            eligibility = 'single_cold'

        if row['cached_tokens'] / row['prompt_tokens'] >= PREFILL_HIT_THRESHOLD:
            kind = 'affinity_no_prefill' if affinity == 'kept' else 'other_no_prefill'
        elif affinity == 'moved':
            kind = 'same_source_moved_reprefill'
        elif previous is not None or affinity == 'kept':
            kind = 'same_source_gap_reprefill'
        else:
            kind = 'cold_new_prefill'
        classifications[id(row)] = (row, {
            'kind': kind, 'source_seq': source_seq, 'source_total': source_total,
            'can_prefix_affinity': eligibility != 'single_cold', 'affinity_eligibility': eligibility,
            'prev_peer': prev_peer, 'same_peer_as_prev': row['peer'] == prev_peer if prev_peer is not None else None,
            'gap_seconds': gap,
        })
    return classifications


def summarise_prefill(captures, classifications):
    counts, gaps = Counter(), []
    saved, computed = 0, 0
    for row in captures:
        sample = classifications.get(id(row))
        if sample is None:
            continue
        _, detail = sample
        kind, gap = detail['kind'], detail['gap_seconds']
        counts[kind] += 1
        if kind == 'affinity_no_prefill':
            saved += row['cached_tokens']
        elif kind != 'other_no_prefill':
            computed += row['prompt_tokens'] - row['cached_tokens']
        if kind == 'same_source_gap_reprefill' and gap is not None:
            gaps.append(gap)
    samples = sum(counts.values())
    cold, interrupted, moved, affinity, other = (
        counts[key] for key in ('cold_new_prefill', 'same_source_gap_reprefill', 'same_source_moved_reprefill',
                                'affinity_no_prefill', 'other_no_prefill'))
    need = cold + interrupted + moved
    return {
        'samples': samples, 'need_reprefill': need, 'need_reprefill_rate': rate(need, samples),
        'cold_new_prefill': cold, 'same_source_gap_reprefill': interrupted,
        'same_source_gap_rate': rate(interrupted, samples), 'same_source_moved_reprefill': moved,
        'same_source_total_reprefill': interrupted + moved,
        'same_source_gap_seconds': distribution(gaps, p50=.5, p90=.9),
        'affinity_no_prefill': affinity, 'affinity_no_prefill_rate': rate(affinity, samples),
        'other_no_prefill': other, 'total_no_prefill': affinity + other,
        'saved_cached_tokens': saved, 'reprefill_computed_tokens': computed,
        'hit_threshold': PREFILL_HIT_THRESHOLD,
    }


def token_throughput(tokens, seconds, precision):
    if tokens is None or tokens <= 0 or seconds is None or seconds <= 0:
        return None
    throughput = number(tokens / seconds)
    return round(throughput, precision) if throughput is not None else None


def recent_prefill_requests(classifications, peer_machine):
    requests = []
    # Classifications are inserted chronologically across scopes before the display limit.
    for row, detail in islice(reversed(classifications.values()), PREFILL_REQUEST_LIMIT):
        source, gap = row['source_key'], detail['gap_seconds']
        prompt, cached = row['prompt_tokens'], row['cached_tokens']
        computed = max(0, prompt - cached)
        ttft, total = row['first_data_seconds'], row['total_seconds']
        completion, note = row.get('completion_tokens'), row.get('note')
        decode_sec, decode_tps = None, None
        if total is not None and ttft is not None and total >= ttft:
            decode_sec = total - ttft
            # Compare the captured decimal timings so 50 ms survives floating-point cancellation.
            if Decimal(str(total)) - Decimal(str(ttft)) >= MIN_DECODE_SECONDS:
                decode_tps = token_throughput(completion, decode_sec, 2)
        requests.append({
            **detail,
            't': row['t'].strftime(TIMESTAMP), 'id': row['id'],
            'peer': row['peer'], 'machine': peer_machine.get(row['peer']), 'status': row['status'],
            'model': row.get('model'), 'stream': row.get('stream'), 'request_bytes': row.get('request_bytes'),
            'note': note if isinstance(note, str) else None, 'peer_kv_usage': row.get('peer_kv_usage'),
            'source_key': source[:8] if source else None,
            'msg_count_hint': row['msg_count_hint'], 'is_multi_turn': row['is_multi_turn'],
            'affinity': row['affinity'], 'gap_seconds': round(gap, 1) if gap is not None else None,
            'prompt_tokens': prompt, 'cached_tokens': cached, 'computed_tokens': computed,
            'created_cache_tokens': row.get('created_cache_tokens'), 'completion_tokens': completion,
            'reasoning_tokens': row.get('reasoning_tokens'), 'image_tokens': row.get('image_tokens'),
            'finish_reason': row.get('finish_reason'),
            'cache_hit_rate': rate(cached, prompt),
            'ttft_seconds': round(ttft, 3) if ttft is not None else None,
            'total_seconds': round(total, 3) if total is not None else None,
            'decode_seconds': round(decode_sec, 3) if decode_sec is not None else None,
            'decode_tps': decode_tps,
            'e2e_tps': token_throughput(completion, total, 2),
            'prefill_tps': token_throughput(computed, ttft, 1),
            'effective_prefill_tps': token_throughput(prompt, ttft, 1),
        })
    return requests


def summarise(entry, d12, captures, seconds, peaks, *, prefill_classes=None):
    secs = max(seconds, 1)
    mins = secs / 60
    p, c, cach, img, rea = (sum(row[key] for row in d12)
                           for key in ('prompt', 'completion', 'cached', 'image', 'reasoning'))
    busy = sum(row['dur'] for row in d12 if row['dur'] is not None)
    status = Counter(row['status'] for row in entry)
    shim_status = tally(d12, 'status')
    notes = [str(row['note'] or '') for row in entry]
    affinity = Counter(row['affinity'] for row in captures if isinstance(row['affinity'], str))
    if prefill_classes is None:
        prefill_classes = classify_prefill(captures)
    return {
        'entry_requests': len(entry), 'entry_200': status[200], 'entry_err': len(entry) - status[200],
        'd12_requests': len(d12), 'rpm': round(len(entry) / mins, 3),
        'rpm_200': round(status[200] / mins, 3), 'd12_rpm': round(len(d12) / mins, 3),
        'success_rate': rate(status[200], len(entry)),
        'empty_stream_count': sum('empty_stream' in note for note in notes),
        'empty_content_count': sum('empty_content' in note for note in notes),
        'timeout_504_count': status[504], 'queue_full_429_count': status[429],
        'shim_499_count': shim_status.get('499', 0), 'shim_by_status': shim_status,
        'overflow_count': sum(row['overflow'] for row in d12),
        'overflow_reject_count': sum(row['overflow_rejected'] for row in d12),
        'peak_sum_load': peaks[0], 'peak_peer_load': peaks[1],
        'prompt_tokens': p, 'completion_tokens': c, 'cached_tokens': cach,
        'computed_prompt_tokens': p - cach, 'image_tokens': img, 'reasoning_tokens': rea,
        'reasoning_ratio': rate(rea, c), 'tpm_in': round(p / mins), 'tpm_cached': round(cach / mins),
        'tpm_out': round(c / mins), 'tpm_total': round((p + c) / mins),
        'tpm_computed_in': round((p - cach) / mins), 'tps_in': round(p / secs, 1),
        'tps_out': round(c / secs, 1), 'tps_total': round((p + c) / secs, 1),
        'tps_out_per_request': round(c / busy, 2) if busy > 0 else None, 'cache_hit_rate': rate(cach, p),
        'entry_latency': distribution((row['seconds'] for row in entry), p50=.5, p90=.9, p99=.99),
        'prompt_len': distribution((row['prompt'] for row in d12), p50=.5, p90=.9),
        'ttft': distribution((row['first_data_seconds'] for row in captures), p50=.5, p90=.9, p95=.95),
        'capture_latency': distribution((row['total_seconds'] for row in captures), p50=.5, p90=.9),
        'affinity': {'new': affinity['new'], 'kept': affinity['kept'], 'moved': affinity['moved'],
                     'hit_rate': rate(affinity['kept'], affinity['kept'] + affinity['moved'])},
        'prefill': summarise_prefill(captures, prefill_classes),
        'external_status_contract': {'by_status': tally(captures, 'status'), 'captures': len(captures)},
        'capture_request_bytes': sum(row['request_bytes'] or 0 for row in captures),
    }


def scopes(peer, peer_machine):
    machine = peer_machine.get(peer) if isinstance(peer, str) else None
    return ('both', 'm' + machine, ('peer', peer)) if machine else ('both',)


def totals_for(entry, d12, captures, seconds, machines, peer_machine, *, prefill_classes=None):
    if prefill_classes is None:
        prefill_classes = classify_prefill(captures)
    entries, shims, metas = defaultdict(list), defaultdict(list), defaultdict(list)
    peaks = defaultdict(lambda: (0, 0))
    for rows, grouped in ((entry, entries), (d12, shims), (captures, metas)):
        for row in rows:
            for scope in scopes(row['peer'], peer_machine):
                grouped[scope].append(row)
            sums, maximums = defaultdict(int), defaultdict(int)
            for name, value in row.get('peer_loads', {}).items():
                for scope in scopes(name, peer_machine):
                    sums[scope] += value
                    maximums[scope] = max(maximums[scope], value)
            for scope, value in sums.items():
                old_sum, old_max = peaks[scope]
                peaks[scope] = (max(old_sum, value), max(old_max, maximums[scope]))

    def stats(scope):
        return summarise(entries[scope], shims[scope], metas[scope], seconds, peaks[scope],
                         prefill_classes=prefill_classes)

    return ({scope: stats(scope) for scope in ('both', *('m' + mach for mach in machines))},
            {peer: stats(('peer', peer)) for peer in peer_machine})


def window_peers(topology, names, cached):
    active = {peer['name']: peer for peer in topology['peers']}
    metadata = {}
    for name in active.keys() | names:
        peer = active.get(name, {})
        saved = as_dict(cached.get(name))
        machine = peer.get('machine') or saved.get('machine') or infer_machine(name)
        if not isinstance(machine, str) or not machine:
            continue
        model = describe_model(None, config_model=peer.get('config_model'))
        # The reported engine model may differ from the configured gateway alias.
        # Compare config IDs when both snapshots have one, so a migration does not
        # carry old model metadata forward while the next live probe is pending.
        previous_config = saved.get('config_model')
        if not peer.get('config_model') or not previous_config or previous_config == peer['config_model']:
            reported = {key: value for key, value in saved.items() if key in MODEL_FIELDS and value is not None}
            model.update(reported)
        gateway_side = peer.get('gateway_side') or saved.get('gateway_side')
        metadata[name] = {'name': name, 'machine': machine,
                          'gateway_side': gateway_side,
                          'active_in_config': name in active, **model}
    machines = sort_machines(peer['machine'] for peer in metadata.values())
    return machines, {peer['name']: peer for peer in sort_peers(metadata.values(), machines)}


def seen_peers(*groups):
    return {name for rows in groups for row in rows
            for name in (row['peer'], *row.get('peer_loads', {})) if isinstance(name, str)}


def window(lo, hi, bmin, raw_from, raw_to):
    topology = discover_topology()
    cached = read_json(model_cache_path())
    entry, events, error = load_router(lo, hi)
    notes = [error] if error else []
    captures, recent_captures, capture_notes = load_captures_for_window(lo, hi)
    names = seen_peers(entry, captures)
    shim_rows = load_shims(lo, hi, notes, topology, cached, names)
    d12 = [dict(row, peer=peer) for peer, rows in shim_rows.items() for row in rows]
    moa, moa_notes, expert_names = load_analysts(lo, hi, topology)
    notes.extend(capture_notes + moa_notes)
    machines, peer_meta = window_peers(topology, names | seen_peers(d12, recent_captures or ()), cached)
    peer_machine = {name: peer['machine'] for name, peer in peer_meta.items()}
    unassigned = sum(scopes(row['peer'], peer_machine) == ('both',) for row in entry)
    if unassigned:
        notes.append('%d 条入口记录未归属任何已知实例，已计入全部合计。' % unassigned)
    if len(d12) > len(entry):
        notes.append('D12 包含重试、会诊、压缩和直连。Token 按 D12 实际处理量统计。')
    seconds = (hi - lo).total_seconds()
    # Classify with the whole window in view, then attribute each sample to its peer and bucket.
    prefill_classes = classify_prefill(captures)
    capped = recent_captures is not None
    recent_classes = classify_prefill(recent_captures) if capped else prefill_classes
    totals, by_peer = totals_for(entry, d12, captures, seconds, machines, peer_machine,
                                 prefill_classes=prefill_classes)
    step = dt.timedelta(minutes=bmin)
    midnight = lo.replace(hour=0, minute=0, second=0, microsecond=0)
    anchor = midnight + ((lo - midnight) // step) * step
    count = (hi - anchor + step - dt.timedelta(microseconds=1)) // step
    buckets = []
    indexed = []
    for rows in (entry, d12, captures):
        mapped = defaultdict(list)
        for row in rows:
            index = min((row['t'] - anchor) // step, count - 1)
            mapped[index].append(row)
        indexed.append(mapped)
    for index in range(count):
        start = anchor + step * index
        span = (min(hi, start + step) - max(lo, start)).total_seconds()
        groups, peers = totals_for(*(rows[index] for rows in indexed), span, machines, peer_machine,
                                   prefill_classes=prefill_classes)
        buckets.append({'t': start.strftime(TIMESTAMP), 'secs': round(span),
                        'partial': span < step.total_seconds(), **groups, 'by_peer': peers})
    return {
        'ok': True, 'range': {'start': raw_from, 'end': raw_to, 'seconds': round(seconds),
                             'bucket_minutes': bmin},
        'server_now': utc_now(), 'machines': machines, 'totals': totals,
        'peers': list(peer_meta), 'peer_meta': peer_meta, 'expert_names': expert_names, 'topology': topology,
        'totals_by_peer': by_peer, 'buckets': buckets, 'by_status': tally(entry, 'status'),
        'by_model': tally(entry, 'model'), 'by_peer': tally(entry, 'peer'), 'by_note': tally(entry, 'note'),
        'overflow_count': totals['both']['overflow_count'],
        'overflow_reject_count': totals['both']['overflow_reject_count'], 'router_events': events,
        'affinity_summary': totals['both']['affinity'], 'prefill_summary': totals['both']['prefill'], 'moa': moa,
        'prefill_requests': recent_prefill_requests(recent_classes, peer_machine),
        'prefill_requests_total': len(recent_classes), 'prefill_requests_capped': capped,
        'external_status_contract': {**totals['both']['external_status_contract'],
                                     'description': EXTERNAL_DESCRIPTION},
        'notes': notes,
    }


def main(args=None):
    args = sys.argv[1:] if args is None else args
    if args == ['live']:
        data = live_snapshot()
    elif len(args) == 3:
        lo, hi = map(parse_t, args[:2])
        try:
            bmin = int(args[2])
        except ValueError:
            bmin = 0
        if not lo or not hi or hi <= lo or not 1 <= bmin <= 1440:
            sys.exit('时间窗口或分桶分钟无效')
        seconds = (hi - lo).total_seconds()
        if seconds > 31 * 86400:
            sys.exit('查询时间窗口不能超过 31 天。')
        if math.ceil(seconds / (bmin * 60)) > 2000:
            sys.exit('查询分桶数不能超过 2000。')
        data = window(lo, hi, bmin, *args[:2])
    else:
        sys.exit('用法：agg.py live | agg.py <起 ISO> <止 ISO> <分桶分钟>')
    print('<<<FUSION_DASH_JSON>>>')
    print(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
    print('<<<FUSION_DASH_END>>>')


if __name__ == '__main__':
    main()
