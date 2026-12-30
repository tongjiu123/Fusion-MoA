#!/usr/bin/env bash
# Linux, run as the account that owns the router. Only one writer at a time.
set -euo pipefail
umask 077
usage() {
  echo 'Usage: ops.sh [status | drain PEER | undrain PEER | router-reload | prober-reload]'
}
say() { printf '\n=== %s\n' "$*"; }
die() { printf '%s\n' "$*" >&2; exit 1; }
ACT=${1:-status}
case "$ACT" in
  help|-h|--help) usage; exit 0 ;;
  status|router-reload|reload|prober-reload) [ "$#" -le 1 ] || die "Unexpected argument" ;;
  drain|undrain) [ "$#" -eq 2 ] || die "Expected a peer name" ;;
  *) usage >&2; exit 1 ;;
esac

D=${FUSION_DEPLOY_DIR:-/opt/fusion-moa}
CONFIG=${FUSION_ROUTER_CONFIG:-$D/backup_router.json}
export FUSION_ROUTER_CONFIG=$CONFIG FUSION_DEPLOY_DIR=$D
[[ $D = /* && $CONFIG = /* ]] || die 'Use absolute deployment and configuration paths'
cd "$D"
python3() { "${FUSION_PYTHON:-$(type -P python3)}" "$@"; }

inventory=$(python3 - "$CONFIG" <<'PY'
import json, re, sys
from pathlib import Path
from urllib.parse import urlsplit

config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
port = int(config.get("listen", "127.0.0.1:18043").rsplit(":", 1)[-1])
if not 1 <= port <= 65535:
    sys.exit("Invalid router port")
print(port)
seen = set()
for peer in config["fusion"]["peers"]:
    name = peer["name"]
    if not re.fullmatch("[A-Za-z0-9_.-]+", name) or name in seen:
        sys.exit("Invalid or duplicate peer name")
    seen.add(name)
    drain_raw = peer.get("drain_file")
    drain = Path(drain_raw) if drain_raw else None
    if not drain or drain.parent.resolve() != Path.cwd().resolve() or drain.name != "DRAIN-" + name:
        sys.exit(f"Align {name}'s drain_file with FUSION_DEPLOY_DIR and the prober")
    url = urlsplit(peer.get("openai_base") or config["fusion"]["openai_base"])
    if url.scheme != "http" or not url.hostname or url.username or url.password:
        sys.exit(f"Expected a plain internal HTTP gateway for {name}")
    print(name, url.netloc)
if not seen:
    sys.exit("No peers configured")
PY
)
{
  read -r PORT
  PEERS=()
  ADDRESSES=()
  while read -r peer address; do
    PEERS+=("$peer")
    ADDRESSES+=("$address")
  done
} <<< "$inventory"

if [ "$ACT" != status ]; then
  exec 9>"$D/.fusion-ops.lock"
  flock -n 9 || die 'Another operation is in progress'
fi
prober_pids() { pgrep -f '[r]emote_engine_prober\.py( |$)'; }
http_code() {
  local result
  result=$(curl -s --noproxy '*' --max-time "${2:-3}" -o /dev/null -w '%{http_code}' "$1") || result=000
  printf '%s\n' "$result"
}
health_code() { http_code "http://$1/health"; }
rkey() {
  python3 - "$CONFIG" <<'PY'
import json
import sys
from pathlib import Path

try:
    config = json.loads(Path(sys.argv[1]).read_text())
    keys = config.get("api_keys") or [config.get("api_key", "")]
    key = keys[0] if keys else ""
except (OSError, ValueError):
    key = ""
if not key or "\n" in key or "\r" in key:
    sys.exit(1)
print(key)
PY
}
router_curl() {
  local key
  key=$(rkey) || return 1
  printf 'Authorization: Bearer %s\n' "$key" | curl -s --noproxy '*' -H @- "$@"
}
router_models() {
  local result
  result=$(router_curl --max-time 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:${PORT}/v1/models) || result=000
  printf '%s\n' "$result"
}

# 单次读取同时检查 HTTP 200、JSON 类型及计数，避免把超时/503/缺字段误当 0/0。
gw_read() {
  local response
  response=$(curl -s --noproxy '*' --max-time 3 -w '\n%{http_code}' "http://$1/health") || return 1
  [ "${response##*$'\n'}" = 200 ] || return 1
  python3 -c 'import json, sys
try:
    d = json.load(sys.stdin)
    active, queued, max_active, max_queued = (d[k] for k in (
        "active_requests", "queued_requests", "max_active_requests", "max_queued_requests"))
    maintenance = d["maintenance"]
    timeout = d["queue_timeout_seconds"]
    if (any(type(n) is not int or n < 0 for n in (active, queued, max_active, max_queued))
            or type(maintenance) is not bool or type(timeout) not in (int, float) or timeout < 0):
        sys.exit(1)
    print(active, queued, max_active, max_queued, int(maintenance), timeout)
except (ValueError, KeyError, TypeError):
    sys.exit(1)' <<< "${response%$'\n'*}"
}
gw_print() {
  local active queued max_active max_queued maintenance timeout
  read -r active queued max_active max_queued maintenance timeout <<< "$1"
  printf '200 active=%s/%s queued=%s/%s timeout=%ss maintenance=%s' \
    "$active" "$max_active" "$queued" "$max_queued" "$timeout" "$maintenance"
}
rpid() {
  # 只认实际绑定 ${PORT} 的 PID。
  ss -lntpH "( sport = :${PORT} )" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -un | paste -sd ' ' -
}
rlisten() {
  local rows
  rows=$(ss -lntpH "( sport = :${PORT} )") || return 1
  awk 'NF { n++ } END { print n+0 }' <<< "$rows"
}
rconn() {
  local rows
  rows=$(ss -tnpH state established "( sport = :${PORT} )") || return 1
  # 看不到进程归属时，用总数兜底，避免误读为零。
  awk -v pid="pid=$1," '
    NF { all++; if (index($0,pid)) mine++ }
    END { print mine ? mine : all+0 }' <<< "$rows"
}

drain_path() { printf '%s/DRAIN-%s\n' "$D" "$1"; }

require_remaining_peer() {
  local peer
  for peer in "${PEERS[@]}"; do
    case " $* " in
      *" $peer "*) continue ;;
    esac
    if [ ! -e "$(drain_path "$peer")" ]; then return 0; fi
  done
  die "操作会让 ${#PEERS[@]} 组全部排空，路由会回退全池。至少保留一组可接流量。"
}

# 持久标记优先。兼容旧探活器时，检查当前轮次的日志事件。
require_manual_flag() {
  local peer=$1 running=0
  if prober_pids >/dev/null; then running=1; fi
  if ! python3 - "$peer" "$(drain_path "$peer")" "$running" <<'PY'
import json
import sys

peer, flag, running = sys.argv[1:]
try:
    with open(flag, "rb") as drain:
        contents = drain.read(65)
except FileNotFoundError:
    sys.exit(0)
except OSError:
    sys.exit(1)
if contents == b"prober-auto\n":
    sys.exit(1)
if contents or running != "1":
    sys.exit(0)

owned = False
seen_start = False
try:
    with open("prober.log", encoding="utf-8", errors="replace") as log:
        for line in log:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("event")
            if kind == "start":
                seen_start = True
                owned = False
            elif seen_start and event.get("peer") == peer:
                if kind in ("drain", "undrain", "released"):
                    owned = kind == "drain"
except OSError:
    sys.exit(0)
sys.exit(1 if owned else 0)
PY
  then
    die "$peer 的排空可能由探活器控制。先核对 prober.log、恢复上游，再建立人工排空。"
  fi
}

set_drain() {
  local peer flag
  require_remaining_peer "$@"
  for peer in "$@"; do require_manual_flag "$peer"; done
  for peer in "$@"; do
    flag=$(drain_path "$peer")
    if [ ! -e "$flag" ]; then
      (set -o noclobber; echo operator > "$flag") || die "创建 $flag 失败，检查现有标记"
    fi
    require_manual_flag "$peer"
    printf '  %s 已排空，等待在途请求自然结束\n' "$peer"
  done
}

router_reload() (
  local listeners old new cgt has left i
  local -a pids
  listeners=$(rlisten) || die "不能读取 ${PORT} 监听"
  read -r -a pids <<< "$(rpid)"
  [ "$listeners" = 1 ] && [ "${#pids[@]}" = 1 ] || die "${PORT} 应只有一个可识别的监听进程，先查 ss -lntpH"
  old=${pids[0]}
  [ "$old" = "${old_pid:-$old}" ] || die "Listener changed before handoff"
  say "${PORT} 旧路由 PID ${old}，先用 SO_REUSEPORT 起新进程"

  # 保留启动 PID，交接失败时只终止这次启动的进程。
  (
    cd "$D" || exit 1
    MALLOC_ARENA_MAX=4 exec nohup setsid "${FUSION_PYTHON:-python3}" -u cluster/router/backup_router.py --config "$CONFIG"
  ) >> "$D/backup-router.log" 2>&1 < /dev/null 9>&- &
  new=$!
  trap "kill $new 2>/dev/null || true" EXIT
  sleep 4
  listeners=$(rlisten) || die "不能读取 ${PORT} 监听"
  read -r -a pids <<< "$(rpid)"
  [ "$listeners" = 2 ] && [ "${#pids[@]}" = 2 ] || die "新路由未确认监听，保留旧进程，查 backup-router.log"
  case " ${pids[*]} " in *" $old "*) ;; *) die "旧路由已离开监听，人工核对" ;; esac
  case " ${pids[*]} " in *" $new "*) ;; *) die "启动的新路由未监听，保留旧进程" ;; esac
  [ "$(health_code 127.0.0.1:${PORT})" = 200 ] || die "入口 /health 非 200，保留旧进程，检查新 PID $new"

  # /proc 的 SigCgt 第 15 位表示已安装 SIGTERM 处理器。
  cgt=$(awk '/^SigCgt:/{print $2}' "/proc/$old/status" 2>/dev/null) || die "无法读取 SigCgt"
  has=$(python3 -c 'import sys; print((int(sys.argv[1],16) >> 14) & 1)' "$cgt") || die "无法读取 SigCgt"
  if [ "$has" = 1 ]; then
    say "旧路由捕获 SIGTERM，停止接新连接，保留在途直至结束（最多 7200s）"
  else
    say "旧路由未捕获 SIGTERM，先等待其在途归零（最多 600s）"
    local deadline=$((SECONDS + 600))
    while :; do
      left=$(rconn "$old") || die "无法确定旧路由在途数，保留旧进程"
      [ "$left" = 0 ] && break
      [ "$SECONDS" -lt "$deadline" ] || die "旧路由仍有 $left 条在途，保留旧进程"
      sleep 5
    done
  fi
  kill -TERM "$old" || die "无法向旧路由发送 SIGTERM"
  trap - EXIT
  for ((i=0; i<20; i++)); do
    if [ "$(rlisten)" = 1 ] && [ "$(rpid)" = "$new" ]; then break; fi
    sleep 1
  done
  [ "$(rlisten)" = 1 ] && [ "$(rpid)" = "$new" ] || die "监听交接未完成，查 backup-router.log"
  [ "$(router_models)" = 200 ] || die "新入口 /v1/models 非 200，查 backup-router.log"
  say "New listener PID $new, /v1/models HTTP 200. Verify streaming separately."
)

case "$ACT" in
  status)
    printf 'Router :%s /health %s\n' "$PORT" "$(health_code "127.0.0.1:$PORT")"
    for index in "${!PEERS[@]}"; do
      peer=${PEERS[$index]}
      state=enabled
      if [ -e "$(drain_path "$peer")" ]; then state=drained; fi
      printf '%-20s %-8s ' "$peer" "$state"
      if data=$(gw_read "${ADDRESSES[$index]}"); then gw_print "$data"; else printf 'health unknown'; fi
      printf '\n'
    done ;;
  drain|undrain)
    target=
    for peer in "${PEERS[@]}"; do
      if [ "$peer" = "$2" ]; then target=$peer; fi
    done
    [ -n "$target" ] || die 'Unknown peer'
    if [ "$ACT" = drain ]; then
      set_drain "$target"
    elif [ -e "$(drain_path "$target")" ]; then
      require_manual_flag "$target"
      rm -- "$(drain_path "$target")"
      say "$target enabled"
    fi ;;
  prober-reload)
    # Only the watchdog may signal its own child. Validate the map first.
    python3 -B -c 'import runpy; runpy.run_path("cluster/router/remote_engine_prober.py")'
    touch "$D/RELOAD-prober"
    say 'Queued a prober refresh. Check the watchdog journal and prober.log after 20 seconds.' ;;
  router-reload|reload)
    # Never signal an unrelated service occupying the same port.
    old_pid=$(rpid)
    [[ $old_pid =~ ^[0-9]+$ ]] || die 'Expected a single router listener'
    grep -zEq '(^|/)backup_router\.py$' "/proc/$old_pid/cmdline" || die 'Unexpected listener'
    router_reload ;;
esac
