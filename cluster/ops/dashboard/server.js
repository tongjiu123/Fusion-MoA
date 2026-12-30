#!/usr/bin/env node
'use strict';

const http = require('node:http');
const fs = require('node:fs');
const net = require('node:net');
const path = require('node:path');
const { spawn } = require('node:child_process');

const HERE = fs.realpathSync(__dirname);
const AGG = path.join(HERE, 'agg.py');
const PORT = Number(process.env.FUSION_PORT || 18099);
const MAX_CONCURRENT_Q = Number(process.env.FUSION_MAX_CONCURRENT_Q || 2);
const MAX_QUEUED_Q = 4;
const BIND = process.env.FUSION_BIND || '127.0.0.1';
const HOST = BIND;
const MODE = 'local';
const BEGIN = '<<<FUSION_DASH_JSON>>>';
const END = '<<<FUSION_DASH_END>>>';
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
};

if (!Number.isInteger(PORT) || PORT < 0 || PORT > 65535) {
  console.error('FUSION_PORT 必须是 0–65535 的整数。');
  process.exit(1);
}
if (!Number.isInteger(MAX_CONCURRENT_Q) || MAX_CONCURRENT_Q < 1) {
  console.error('FUSION_MAX_CONCURRENT_Q 必须是正整数。');
  process.exit(1);
}
const baseEnv = { ...process.env };
const children = new Set();
let closing = false;

function killGroup(child, signal = 'SIGKILL') {
  if (!child.pid) return;
  try { process.kill(-child.pid, signal); }
  catch { child.kill(signal); }
}

function run(command, args, timeoutMs, { signal } = {}) {
  if (closing || signal?.aborted || timeoutMs <= 0) {
    return Promise.resolve({ timeout: true, out: '', err: '' });
  }
  return new Promise(resolve => {
    const child = spawn(command, args, {
      cwd: HERE,
      env: baseEnv,
      detached: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    children.add(child);
    const out = [];
    const err = [];
    let size = 0;
    let failure = '';
    let timedOut = false;
    let killTimer;
    const abort = () => {
      clearTimeout(timer);
      killGroup(child, 'SIGTERM');
      killTimer = setTimeout(() => killGroup(child), 2000);
    };
    const collect = chunks => chunk => {
      size += chunk.length;
      if (size <= 64 * 1024 * 1024) chunks.push(chunk);
      else {
        failure = '采集响应超过 64 MiB，请缩小时间范围或增大分桶。';
        killGroup(child);
      }
    };
    const timer = setTimeout(() => {
      timedOut = true;
      killGroup(child);
    }, timeoutMs);
    signal?.addEventListener('abort', abort, { once: true });
    child.stdout.on('data', collect(out));
    child.stderr.on('data', collect(err));
    child.on('error', error => {
      failure = error.code === 'ENOENT' ? `缺少命令 ${command}。` : String(error.message);
    });
    child.on('close', code => {
      clearTimeout(timer);
      clearTimeout(killTimer);
      signal?.removeEventListener('abort', abort);
      children.delete(child);
      resolve({
        code, failure, timeout: timedOut,
        out: Buffer.concat(out).toString('utf8'),
        err: Buffer.concat(err).toString('utf8'),
      });
    });
  });
}

async function collect(args, timeoutMs, signal) {
  const result = await run(process.env.FUSION_PYTHON || 'python3',
    ['-I', '-B', AGG, ...args], timeoutMs, { signal });
  const output = result.out || '';
  const first = output.indexOf(BEGIN);
  const last = output.lastIndexOf(END);
  if (first < 0 || last <= first + BEGIN.length) return { ok: false, error: result.timeout ? '采集超时。' : '采集失败，请检查部署目录、配置和日志权限。' };
  try {
    const data = JSON.parse(output.slice(first + BEGIN.length, last));
    if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error();
    return data;
  } catch {
    return { ok: false, error: '采集器返回的 JSON 无法解析。' };
  }
}

const queryJobs = new Map();
const queryQueue = [];
let runningQueries = 0;

function startQueuedQueries() {
  while (!closing && runningQueries < MAX_CONCURRENT_Q && queryQueue.length) {
    const job = queryQueue.shift();
    job.running = true;
    runningQueries++;
    runQuery(job);
  }
}

async function runQuery(job) {
  try {
    job.resolve(await collect(job.args, 240000, job.controller.signal));
  } catch (error) {
    job.reject(error);
  } finally {
    runningQueries--;
    if (queryJobs.get(job.key) === job) queryJobs.delete(job.key);
    startQueuedQueries();
  }
}

function subscribeQuery(key, args, res) {
  let job = queryJobs.get(key);
  if (!job) {
    if (queryQueue.length >= MAX_QUEUED_Q) return null;
    job = { key, args, subscribers: new Set(), controller: new AbortController(), running: false };
    job.promise = new Promise((resolve, reject) => {
      job.resolve = resolve;
      job.reject = reject;
    });
    queryJobs.set(key, job);
    queryQueue.push(job);
  }

  job.subscribers.add(res);
  res.once('close', () => {
    if (res.writableEnded) return;
    job.subscribers.delete(res);
    if (job.subscribers.size || queryJobs.get(key) !== job) return;
    queryJobs.delete(key);
    if (job.running) {
      job.controller.abort();
    } else {
      queryQueue.splice(queryQueue.indexOf(job), 1);
      job.resolve();
    }
  });
  startQueuedQueries();
  return job.promise;
}

let liveCache = null;
let livePending = null;
const LIVE_TTL_MS = 4000;

async function collectLive() {
  if (liveCache && Date.now() - liveCache.at < LIVE_TTL_MS) return liveCache.data;
  if (livePending) return livePending;
  livePending = collect(['live'], 25000).then(data => {
    if (data && data.ok) liveCache = { at: Date.now(), data };
    return data;
  }).finally(() => {
    livePending = null;
  });
  return livePending;
}

function parseTime(value) {
  const match = value.match(/^(\d{4})-(\d{2})-(\d{2})T\d{2}:\d{2}:\d{2}(?:\.(\d{1,6}))?(?:Z|[+-]\d{2}:\d{2})$/);
  if (!match) return null;
  const [, yyyy, mm, dd, fraction = ''] = match;
  const year = Number(yyyy);
  const month = Number(mm);
  const day = Number(dd);
  const leap = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
  const days = [31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  const hours = Number(value.slice(11, 13));
  const milliseconds = Date.parse(value);
  if (year < 1 || !(day >= 1 && day <= days[month - 1]) || hours >= 24 || !Number.isFinite(milliseconds)) {
    return null;
  }
  // Date.parse truncates fractional seconds to milliseconds; the collector accepts microseconds.
  return BigInt(milliseconds) * 1000n + BigInt(fraction.padEnd(6, '0').slice(3));
}

const server = http.createServer(async (req, res) => {
  const send = (code, type, body) => {
    res.writeHead(code, {
      'Content-Type': type, 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
    });
    res.end(body);
  };
  const json = (code, body) => {
    send(code, 'application/json; charset=utf-8', JSON.stringify(body));
  };
  try {
    // A local-only deployment should reject a browser's DNS-rebinding requests.
    const allowed = new Set(['localhost', '127.0.0.1', '[::1]', BIND.toLowerCase()]);
    if (!allowed.has((req.headers.host || '').toLowerCase().replace(/:\d+$/, ''))) {
      return json(403, { ok: false, error: 'Host header rejected.' });
    }
    if (req.method !== 'GET') return json(405, { ok: false, error: '仅支持 GET。' });
    let pathname;
    let url;
    try {
      pathname = decodeURIComponent(req.url.split('?')[0]);
      url = new URL(req.url, 'http://localhost');
    } catch {
      return json(400, { ok: false, error: '请求地址无效。' });
    }
    if (!pathname.startsWith('/') || pathname.includes('\\') || pathname.includes('\0') ||
        pathname.split('/').some(part => part.startsWith('.'))) {
      return json(403, { ok: false, error: '禁止访问。' });
    }

    if (pathname === '/api/meta') {
      return json(200, { ok: true, mode: MODE, host: HOST, platform: process.platform, node: process.version });
    }
    if (pathname === '/api/ping') {
      return json(200, { ok: true, mode: MODE, server_now: new Date().toISOString() });
    }
    if (pathname === '/api/live') {
      const start = Date.now();
      const data = await collectLive();
      return json(200, { ...data, mode: MODE, took_ms: Date.now() - start });
    }
    if (pathname === '/api/q') {
      const start = Date.now();
      const from = url.searchParams.get('from') || '';
      const to = url.searchParams.get('to') || '';
      const bucket = url.searchParams.get('bucket') ?? '30';
      const lo = parseTime(from);
      const hi = parseTime(to);
      if (lo === null || hi === null || lo >= hi) {
        return json(400, { ok: false, error: '请输入带时区的 ISO 时间，且起点须早于终点。' });
      }
      const bucketMinutes = Number(bucket);
      if (!/^\d{1,4}$/.test(bucket) || bucketMinutes < 1 || bucketMinutes > 1440) {
        return json(400, { ok: false, error: '分桶必须是 1–1440 分钟的整数。' });
      }
      const seconds = Number(hi - lo) / 1e6;
      if (seconds > 31 * 86400) {
        return json(400, { ok: false, error: '查询时间窗口不能超过 31 天。' });
      }
      if (Math.ceil(seconds / (bucketMinutes * 60)) > 2000) {
        return json(400, { ok: false, error: '查询分桶数不能超过 2000。' });
      }
      const pending = subscribeQuery(`${from}|${to}|${bucket}`, [from, to, String(bucketMinutes)], res);
      if (!pending) return json(503, { error: '查询繁忙，请稍候重试' });
      const data = await pending;
      if (!res.destroyed) return json(200, { ...data, mode: MODE, took_ms: Date.now() - start });
      return;
    }

    const file = path.resolve(HERE, '.' + (pathname === '/' ? '/index.html' : pathname));
    const type = MIME[path.extname(file).toLowerCase()];
    if (!file.startsWith(HERE + path.sep) || !type || path.basename(file).toLowerCase() === 'server.js') {
      return json(404, { ok: false, error: '没有这个文件。' });
    }
    try {
      const real = await fs.promises.realpath(file);
      if (real !== file || !(await fs.promises.stat(file)).isFile()) {
        return json(404, { ok: false, error: '没有这个文件。' });
      }
      return send(200, type, await fs.promises.readFile(file));
    } catch {
      return json(404, { ok: false, error: '没有这个文件。' });
    }
  } catch (error) {
    console.error(String(error.message));
    return json(500, { ok: false, error: '本机看板服务出错。' });
  }
});

function shutdown() {
  if (closing) return;
  closing = true;
  server.close();
  server.closeAllConnections?.();
  for (const child of children) killGroup(child);
}
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);

server.on('error', error => {
  console.error(String(`看板启动失败。 ${error.message}`));
  process.exitCode = 1;
});
server.listen(PORT, BIND, () => {
  const address = net.isIPv6(BIND) ? `[${BIND}]` : BIND;
  console.log(String(`看板 http://${address}:${server.address().port} (${MODE})`));
});
