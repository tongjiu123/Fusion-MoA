# Fusion-MoA 全栈部署与运维手册

[English](DEPLOYMENT.md) · [组件目录](../cluster/README.md) · [负载均衡原理](LOAD_BALANCER.md)

本文以两台推理节点、四路 D12、三路共享专家为例。四个 Gateway 和四个 Shim 都运行在入口主机上，第二台节点只需提供受保护的引擎接口。首次上线先关闭超长请求救援，用合成请求逐路验证，再开放业务流量。

```text
OpenAI /v1/chat/completions         Anthropic /v1/messages (+ /count_tokens)
             \                       /
              backup_router.py :18043  ----> optional protocol primary
                 |         \                 failure before commit -> Fusion
                 |          Claude Bridge :19037 (one alias per peer)
                 +----------+-----------------------+
                            v                       |
               Gateway x4 ---> shared D16 / D9 / D13 reviewers
                    |                               |
               Reasoning Shim x4 -> D12 engines x4  |
                                                    |
 eligible overflow -> sidecar :18049 -> router (over1m-bg)
                                      -> D16 or idle heavy D12
 prober -> engine health + metrics -> drain flags
 dashboard <- health + logs              portal -> chat endpoints
```

OpenAI 请求由入口直接选 Gateway。Anthropic 请求先由同一个入口选路，再由 Claude Bridge 按别名转给该路 Gateway。D12 是唯一能给出最终回答和工具调用的执行模型。D16、D9、D13 只给建议，实际工具由调用方执行。应用接入 [v0.10.2 统一框架](OVER1M_AND_UNIFIED_MOA.md) 需要单独调用其接口。

## 软硬件与端口规划

在 Linux 上准备独立的非特权账号 `fusion`，将全新的部署副本放在该账号拥有的 `/opt/fusion-moa`。下文在同一个 Bash 会话中以该账号执行，标有 `sudo` 的系统安装步骤由管理员完成。若使用其他目录，须同步修改 JSON 里的绝对路径、服务单元、环境文件和日志轮转规则。

需要带 venv、pip 的 Python 3.10，Bash 4+、curl、GNU coreutils、procps、util-linux、iproute2、systemd 和 logrotate。看板另需 Node.js 18+。Gateway 和 Bridge 分开安装依赖。推理引擎、模型权重和驱动由部署方提供。按实际模型、上下文长度和并发实测显存与主存，不能直接把默认准入上限当作硬件容量。

```bash
cd /opt/fusion-moa
umask 077
export FUSION_DEPLOY_DIR="$PWD" D="$PWD"
export FUSION_ROUTER_CONFIG="$D/backup_router.json"
python3 -m venv .venv
python3 -m venv .venv-bridge
. .venv/bin/activate
export FUSION_PYTHON="$D/.venv/bin/python3"
python3 -m pip install -r cluster/gateway/requirements.txt -r cluster/over1m_sidecar/requirements.txt
.venv-bridge/bin/python3 -m pip install -r cluster/gateway/adapters/claude_bridge/requirements.txt
mkdir -p runs
```

只对外开放经过 TLS、鉴权、限流和请求体大小控制的入口。代理需关闭 SSE 缓冲、放宽长请求超时，并剥离外部传入的 `X-Fusion-Traffic-Class` 和 `X-Fusion-Over1M-*`，否则同机代理会让外部请求看起来来自回环地址。后端明文 HTTP 仅走受保护网络或认证隧道，限制图片下载的出站权限，管理界面只对运维人员开放。

`198.51.100.12` 是文档保留地址。先用 `export NODE2=实际主机名` 指定第二台推理主机，再替换路由配置中两处对应的指标地址。若用本地隧道，Shim 目标端口和指标端口要一起调整。

| Peer | Gateway | Shim | D12 | 车道 | Bridge alias |
| --- | ---: | ---: | --- | --- | --- |
| node1-a | 19036 | 19391 | 127.0.0.1:19390 | 快 | fusion-peer-node1-a |
| node1-b | 19126 | 19401 | 127.0.0.1:19400 | 重 | fusion-peer-node1-b |
| node2-a | 19046 | 19411 | 198.51.100.12:19390 | 快 | fusion-peer-node2-a |
| node2-b | 19056 | 19421 | 198.51.100.12:19400 | 重 | fusion-peer-node2-b |

| 服务 | 端口 | 检查路径 |
| --- | --- | --- |
| Router | 18043 | `/health`, `/v1/models` |
| Claude Bridge | 19037 | `/health/liveliness` |
| D16 / D9 / D13 | 19392 / 19393 / 19394 | `/v1/models` |
| Over-1M | 18049 | `/health`, `/stats` |
| Dashboard / Portal | 18099 / 19080 | `/api/ping`, `/health` |

## 1. 部署推理引擎与共享专家

每个模型实例提供独立的 OpenAI-compatible 服务。例如在已安装兼容版 vLLM 的主机上，将 `MODEL_DIR` 和 `MODEL_ID` 设为本地模型路径及对外服务名，执行 `vllm serve "$MODEL_DIR" --served-model-name "$MODEL_ID" --host 127.0.0.1 --port 19390`。给每个副本分配独立设备组，启用前缀缓存。按表中端口启动第二路 D12 和三路专家，先确认文本补全，再测多模态。

将每个实例 `/v1/models` 的结果与 [Gateway 模板](../cluster/gateway/config/gateway.template.json) 中各个 `V0948_*_MODEL` 核对。示例中的专家接口只允许本机可信调用。如需密钥，可在本机用受控代理注入。Shim 的输出预算重试需要 `/tokenize`。探活器需能在内部免鉴权访问 `/health` 与兼容 vLLM 的 `/metrics`。

```bash
: "${NODE2:?Set NODE2 to the protected second engine host}"
for host in 127.0.0.1 "$NODE2"; do
  for port in 19390 19400; do
    curl -fsS --max-time 5 "http://$host:$port/health"
    curl -fsS --max-time 5 "http://$host:$port/metrics" |
      grep -E 'vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc)'
  done
done
for port in 19392 19393 19394; do
  curl -fsS "http://127.0.0.1:$port/v1/models"
done
```

**可选的沐曦 C550 方案**使用 FlagOS vLLM 0.32。先按[补丁说明](../cluster/engine_patches/README.md)核对镜像、设备拓扑与只读挂载，再分别在两台机器运行 `bash cluster/engine_patches/launch_local_tp2.sh.template node1 all` 和同一命令的 `node2 all` 版本。启动器会替换同名容器，请先用单个槽位做验证。默认只绑定回环地址。跨机访问请配置受保护的转发，或在第二台机器指定受限的 `BIND_HOST` 并配置 `VLLM_API_KEY`。

a 快车道不做 L2 卸载，b 重车道默认预留 160 GiB 主存作为原生 L2 KV，两路均采用 MTP-3，CUDA Graph 最大捕获尺寸为 96。需要撤销 L2 时，排空后带 `HEAVY_KV_OFFLOAD_GB=0` 重启对应实例。

## 2. 部署 Reasoning Shim，热切换思考策略

从部署根目录启动，便于看板读取请求元数据。第一路本地引擎无需密钥时用 local 版，其余示例用可指定主机的 remote 版，参数依次为监听端口、目标端口、目标主机。通过密钥管理工具将第二台机器的**引擎密钥**放在权限为 0600 的 `.api-key` 中。只有受保护的免密端点才可去掉对应的密钥文件设置。

Shim 会补齐 JSON 消息和 SSE 增量中的 `reasoning_content`，处理思考边界。若只有输出预算超限，可根据精确计数缩减后重试一次。下面关闭正文采集，仍应保护请求元数据日志。

```bash
export SHIM_CAPTURE_DIR=''
cp -n cluster/router/THINKING-POLICY.example "$D/THINKING-POLICY"
python3 -u cluster/router/d12_reasoning_shim_local.py 19391 19390 >>shim-19391.log 2>&1 &
python3 -u cluster/router/d12_reasoning_shim_remote.py 19401 19400 127.0.0.1 >>shim-19401.log 2>&1 &
for pair in '19411 19390' '19421 19400'; do
  read -r shim engine <<< "$pair"
  SHIM_UPSTREAM_KEY_FILE="$D/.api-key" python3 -u cluster/router/d12_reasoning_shim_remote.py \
    "$shim" "$engine" "$NODE2" >>"shim-$shim.log" 2>&1 &
done
```

`THINKING-POLICY` 由**入口路由**在每次生成和健康检查时读取。可选 `passthrough`、`cap-medium`、`cap-low`、`default-off`、`default-off-cap-low`、`force-off`。文件缺失或内容无效时回到 `passthrough`。下列函数在同一目录原子替换开关。入口启动后，从 `/health` 的 `thinking_policy` 检查生效值。

```bash
switch_mode() {
  local tmp
  tmp=$(mktemp "$D/.$1.XXXXXX") || return 1
  printf '%s\n' "$2" > "$tmp" && mv -f "$tmp" "$D/$1"
}
switch_mode THINKING-POLICY default-off-cap-low
```

## 3. 部署多路 Gateway 和多路 Claude Bridge

先复制配置。键和值均为字符串，进程环境变量优先。

```bash
cp -n cluster/gateway/config/gateway.template.json "$D/gateway.local.json"
```

编辑 `gateway.local.json`，校对模型名和专家地址。完整模式保留 `proposal_review`，共享评审时限为 120 秒。只验证托管执行链时可用 `--mode d12-only`。每个 Gateway 默认最多 24 个运行请求、32 个排队请求，排队超时 900 秒。相应上限设为 0 会解除限制，小显存部署先调低。多模态模板最多保留 32 个附件。视频探测需在 `FUSION_MEDIA_PROBE_PYTHON` 对应环境中安装 OpenCV，动图转换还需 ffmpeg。常规运行保持 `FUSION_CAPTURE_DIR` 为空。

```bash
for pair in '19036 19391' '19126 19401' '19046 19411' '19056 19421'; do
  read -r gw shim <<< "$pair"
  FUSION_PORT="$gw" D12_BASE_URL="http://127.0.0.1:$shim/v1" \
    FUSION_RUN_ID="peer-$gw" FUSION_RUNS_DIR="$D/runs/$gw" \
    FUSION_MAINTENANCE_FILE="$D/MAINTENANCE-$gw" PYTHON="$FUSION_PYTHON" \
    bash cluster/gateway/run_gateway.sh --config "$D/gateway.local.json" --mode full \
    >>"gateway-$gw.log" 2>&1 &
done
```

等四个 Gateway 就绪后再启动 Bridge。逐项核对 [Bridge YAML](../cluster/gateway/adapters/claude_bridge/litellm.template.yaml)。每路 `anthropic_model` 必须恰好对应一个 `model_name`，其 `api_base` 必须等于该路 `openai_base`。默认通用别名指向第一路。如果四路都用通用别名，即使入口均衡选路，`/v1/messages` 也会集中到第一路。改动映射后用 `LITELLM_CONFIG` 指定私有 `litellm.local.yaml` 的绝对路径。

```bash
for gw in 19036 19126 19046 19056; do curl -fsS "http://127.0.0.1:$gw/health"; done
LITELLM_BIN="$D/.venv-bridge/bin/litellm" \
  bash cluster/gateway/adapters/claude_bridge/run_bridge.sh >>bridge-19037.log 2>&1 &
```

检查 `bridge-19037.log` 中是否有回调加载失败。单个 Bridge 仍是共同故障点。[可选 TCP 转发器](../cluster/router/bridge_forward.py)依次接收监听地址、监听端口、目的地址、目的端口，本身不提供加密或鉴权。

## 4. 部署入口负载均衡与多厂商故障接管

从模板生成私有配置。通过密钥管理工具为 `api_keys` 注入非空的随机调用密钥数组。空数组会关闭鉴权，禁止直接用公开占位值提供服务。

```bash
cp -n cluster/router/backup_router.template.json "$FUSION_ROUTER_CONFIG"
chmod 600 "$FUSION_ROUTER_CONFIG"
```

替换第二台主机地址并核对 `drain_file` 位置。`heavy_lane_peers` 保留两条 b 重车道，`capture_dir` 保持 null。入口支持 `kimi-k3.1-pro`、`kimi-k3`、`kimi-k3.2-flash`、`glm-5.3`、`deepseek-flash`、`qwen4-35b-a3b` 和 `minimax-m4`。每个模型的 `primary` 默认为空，直接走 Fusion。只有获准将数据送给外部厂商时，才把相应模型的 `primary` 改成下列结构，替换已获准的服务地址并去掉不支持的协议。

```json
{
  "base_url": "https://provider.example/v1",
  "anthropic_base_url": "https://provider.example/v1",
  "api_key_env": "PROVIDER_API_KEY",
  "timeout_seconds": 60
}
```

通过服务环境注入对应变量。省略 `api_key_env` 会把调用方凭据转发给厂商。已指定变量名但未注入值时转入本地 Fusion。主服务收到原始请求和原始模型别名，需要事先向调用方说明实际模型、接管条件和数据去向。具体状态码、前缀亲和、KV 水位和 SSE 提交边界见[负载均衡详解](LOAD_BALANCER.md)。

若要启用本地计数和超长预检，**启动前**执行 `export ROUTER_OVER1M_TOKENIZER_PATH="$D/tokenizer.json"`，在同目录提供匹配的 `chat_template.jinja`。路由会校验 `_OVER1M_DIGEST`。词表不匹配时停用本地分词器，无法本地计算的 Messages 请求交给 Bridge。更换模型后须重新确认上下文上限及计数前提，或用 `ROUTER_FAST_REJECT_OVER_1M=0` 关闭这条特定模型的超长判断路径。

```bash
curl -fsS http://127.0.0.1:19037/health/liveliness
python3 - <<'PY'
import os
from cluster.router.backup_router import Config
cfg = Config(os.environ["FUSION_ROUTER_CONFIG"])
if not cfg.api_keys or any(not k.strip() or k.startswith("REPLACE_") for k in cfg.api_keys):
    raise SystemExit("Provision private router keys before starting")
print(cfg.host, cfg.port, [p.name for p in cfg.fusion_peers], sorted(cfg.heavy_lane_peers))
PY
```

确认检查全部通过后，**只选一种启动方式**。若用 systemd，跳过下面两条命令，按第 6 步启动，将持久环境变量写入受保护的 `router.env`。若仅在当前终端做联调，可在后台启动下列两个进程。

```bash
python3 -u cluster/router/backup_router.py --config "$FUSION_ROUTER_CONFIG" >>backup-router.log 2>&1 &
python3 -u cluster/router/remote_engine_prober.py >>prober.log 2>&1 &
```

支持 `SO_REUSEPORT` 的 Linux 上，手动模式由原账号在相同环境中执行 `bash cluster/ops/ops.sh router-reload`。托管模式执行 `sudo systemctl reload fusion-supervise`。地址、端口保持不变。新进程先绑定，脚本核验两个监听和健康状态，再向旧进程发信号，允许在途请求最多用 7,200 秒结束。这样可避免计划内的监听中断。亲和表和预留计数只在进程内有效，仍要单独验证长连接。内核不支持共享监听时安排维护窗口。

## 5. 可选的 Over-1M 通用旁路与 ≤1M 前台四层隔离

入口和所有上游健康前，保持 `OVER1M-RESCUE` 缺失或写入 `off`。**开关位置由路由源码路径决定**，按本目录结构位于部署根目录，与私有配置文件名无关。

[旁路服务单元](../cluster/ops/systemd/fusion-over1m-sidecar.service.template)使用通用策略，关闭嵌套 MoA，总时限 300 秒，最大扇出为 4。提供前述分词器和模板。`.shim-upstream-key` 在这里保存的是**路由调用凭据**，与 `.api-key` 中的引擎密钥分开。也可以在 `over1m.env` 里设置 `OVER1M_UPSTREAM_API_KEY_FILE=/opt/fusion-moa/backup_router.json`，使用第一把入口密钥。必须是 `fusion` 所有、权限为 0600 的普通文件，不能是软链接。携带凭据的上游固定为 `http://127.0.0.1:18043/v1`。启动后等服务就绪再探测。

```bash
sudo install -m 0644 cluster/ops/systemd/fusion-over1m-sidecar.service.template \
  /etc/systemd/system/fusion-over1m-sidecar.service
sudo systemctl daemon-reload
sudo systemctl enable --now fusion-over1m-sidecar.service
curl -fsS http://127.0.0.1:18049/health
curl -fsS http://127.0.0.1:18049/stats
```

1. **进程与资源隔离**。旁路单独运行，设置 `Nice=15`、`CPUQuota=200%`、`IOSchedulingClass=idle`、`OOMScoreAdjust=500` 和 `MemoryMax=8G`。
2. **全池三色水位**。只要有可见排队、没有可用负载读数、活跃占比超过 35% 或重车道 KV 达到 70%，红灯拒绝新救援。活跃占比超过 15% 或重车道 KV 达到 50% 为黄灯，每个路由进程最多 2 个救援。绿灯最多 4 个。
3. **低优先级标签**。从回环地址返回的 `over1m-bg` 子请求禁止进快车道、访问主厂商、改写前缀亲和表或递归救援。每次调用重新检查水位，资源不足时返回 429。
4. **闲置 D16 清道夫**。优先使用有余量且无排队的 D16。只有绿灯还可以原子预留空闲的重车道。核对 `over1m_scavenger` 的模型名和 D16 指标地址。没有合适端点时删掉这项，此时黄灯下后台请求全部让行。

先按第 7 步做关闭状态和离线检查，再在隔离的灰度环境中启用。

```bash
switch_mode OVER1M-RESCUE auto
```

开启值只接受 `auto`、`rlm`、`mapreduce`。只有满足溢出条件才进入救援。提交前救援失败时保留原始上下文错误。流式结果在校验完成后回放。四层隔离的目标是保护 ≤1M 的正常路径，无法承诺共享硬件绝对零干扰，也无法保证压缩后信息无损。应同时测量延迟和答案质量。详见[旁路说明](../cluster/over1m_sidecar/README.md)。

## 6. 运维托管、滚动升级与可观测性

仅在没有手动启动入口和探活器时安装看门狗。它负责这两个进程及可选界面。引擎、Shim、Gateway 和 Bridge 需分别用部署方的服务管理器托管，沿用上文的工作目录、命令和环境。旁路使用独立单元。部署根目录中的 `PAUSE-router` 或 `PAUSE-prober` 只暂停自动拉起，不会停止正在运行的进程。

```bash
sudo install -m 0644 cluster/ops/systemd/fusion-supervise.service.template \
  /etc/systemd/system/fusion-supervise.service
sudo systemctl daemon-reload
sudo systemctl enable --now fusion-supervise.service
sudo systemctl status fusion-supervise.service --no-pager
```

[引擎探活器](../cluster/router/remote_engine_prober.py)启动时读取各路 `metrics_url` 的主机和端口。也可显式设置 `FUSION_PROBER_ENGINES_JSON='{"node1-a":["127.0.0.1",19390]}'`，并按需配置 `PROBER_HEAVY_PEERS`。没有显式配置且默认文件不存在时回退到两路本地引擎。检查 `prober.log` 的启动事件，确认没有漏路。

每轮间隔约 5 秒，连续两次探活失败自动摘除，连续两次成功仅撤回自己创建的标记。存在活跃请求但 token 计数停滞也会触发摘除。基础阈值 120 秒，低并发 240 秒，重车道低并发 300 秒，单请求放宽到 450 秒。

滚动升级前确认至少还有一路健康可用。

```bash
bash cluster/ops/ops.sh status
bash cluster/ops/ops.sh drain node1-b
curl -fsS http://127.0.0.1:19126/health
```

等待 `active_requests` 和 `queued_requests` 都为 0。读不到健康信息不能当成空闲。保留排空标记，升级该路引擎、Shim 或 Gateway，逐项检查引擎、直连 Gateway 生成和对应的 Bridge 别名，再重新挂回。不要手工撤销探活器创建的标记。所有路都被摘除时，前台会回退到全池，因此不能靠全部排空来停服。

```bash
bash cluster/ops/ops.sh undrain node1-b
bash cluster/ops/ops.sh status
```

调整成员后重新加载路由，并更新探活器清单。手动模式重启对应探活器，托管模式执行 `bash cluster/ops/ops.sh prober-reload`。结合 `backup-router.log`、`prober.log`、Gateway 跟踪日志、Shim 日志与 `journalctl -u fusion-over1m-sidecar` 排查。按请求数据的敏感等级保护日志。在对应主机审核[轮转模板](../cluster/ops/logrotate/)后安装到 `/etc/logrotate.d/`。为跟踪文件、探活日志和 Shim 元数据单独设置保留周期。清理模板默认只预览，确认保留要求并归档后才使用 `--apply`。

```bash
sudo logrotate -d cluster/ops/logrotate/fusion-moa.template
bash cluster/ops/prune-captures.sh.template --dry-run
```

可在看门狗启动环境中设置 `FUSION_DASHBOARD=1` 和 `FUSION_PORTAL=1` 启用[看板](../cluster/ops/dashboard/README.md)和[门户](../cluster/ops/portal/README.md)。门户另需配置 `.portal-api-keys`。默认门户直接访问单路 Gateway 和 Bridge。要走全池，将 `FUSION_PORTAL_GATEWAY` 和 `FUSION_PORTAL_BRIDGE` 均设为 `http://127.0.0.1:18043`，通过 `FUSION_PORTAL_UPSTREAM_KEY_FILE` 指定只含入口密钥的私有文件。两个界面都要放在访问控制之后。

## 7. 上线冒烟验证与回滚

关闭 Shell 跟踪，只用本地路由测试。下面的函数静默读取密钥，通过标准输入传递请求头。检查 HTTP 状态行和响应正文。

```bash
base=http://127.0.0.1:18043
curl -fsS "$base/health"
read -rsp 'Router key: ' key && printf '\n'
call_router() {
  printf 'Authorization: Bearer %s\n' "$key" |
    curl -sS -i --max-time 360 -H @- -H 'Content-Type: application/json' "$@"
}
call_router "$base/v1/models"
call_router "$base/v1/chat/completions" \
  -d '{"model":"fusion","messages":[{"role":"user","content":"Return the word ready."}],"max_tokens":64}'
call_router "$base/v1/messages" -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"kimi-k3.2-flash","messages":[{"role":"user","content":"Say hello."}],"max_tokens":64,"stream":true}'
call_router "$base/v1/messages/count_tokens" -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"minimax-m4","messages":[{"role":"user","content":"Count this."}]}'
unset key
```

- **协议与准入**。确认两个协议都健康，思考策略正确，四路均上报新鲜 KV 读数。检查 OpenAI 正文非空，Messages 流以 `message_stop` 结束，计数返回正的 `input_tokens`。查看结构化日志中 `route` 是否为 `local_count_tokens`，区分本地计数与桥接回退。
- **分流与缓存**。并发发送首轮内容不同的多组请求，从两个协议的 `peer` 字段核对多路分流。再固定长前缀逐轮追加对话，对比 `affinity_scope`、目标路、首字延迟和引擎 `prefix_cache` 计数增量。只命中同一路不能证明缓存命中。
- **故障接管**。在一次性灰度配置中将一个模型的主服务改为未使用的回环端口，并为命名变量提供测试凭据。验证连接失败后出现 `X-Fusion-Backup: fusion-moa`，随后撤销覆盖。用离线测试模拟节点失败和 SSE 首帧异常，确认提交后没有重复输出。
- **超长开关**。先跑离线灰度测试。关闭旁路时发送经独立计数确认超过原生输入上限及安全余量的合成文本，预期返回上下文错误。在绿灯下打开 `auto` 后重放，核对 `X-Fusion-Over1M-Strategy`、`/stats` 和后台实际选路。验证红灯拒绝，再比较普通请求延迟与队列，最后关闭开关。不要使用真实采集或计费主服务。

```bash
python3 -B -m unittest discover -s cluster/router/tests -p 'test_*.py' -v
python3 -B -m unittest discover -s cluster/over1m_sidecar/tests -p 'test_*.py' -v
PYTHONPATH=cluster/gateway python3 -B -m unittest discover -s cluster/gateway/v0948_next/tests -v
PYTHONPATH=versions/v0.10.2-unified python3 -B -m unittest discover -s versions/v0.10.2-unified/tests -v
```

### 一键回滚与恢复检查

同端口变更前，先将验证过的私有路由配置备份为 `backup_router.json.bak`，权限与原文件一致。托管方式下定义下面的函数后，执行一次 `rollback_router` 即可关闭新救援、恢复配置、热重载并检查健康状态。

```bash
rollback_router() {
  switch_mode OVER1M-RESCUE off || return 1
  local tmp
  tmp=$(mktemp "$D/.rollback.XXXXXX") || return 1
  install -m 0600 "$D/backup_router.json.bak" "$tmp" &&
    mv -f "$tmp" "$FUSION_ROUTER_CONFIG" &&
    sudo systemctl reload fusion-supervise.service &&
    curl -fsS http://127.0.0.1:18043/health
}
```

手动方式将函数中的重载命令换成手动重载命令。成员变更后同步刷新探活器。若需回退代码，逐路排空，恢复上一版程序和对应环境，再还原匹配的 Bridge 映射与路由配置。重新验证两个协议。关闭救援只阻止新准入，等在途救援完成再停旁路服务。
