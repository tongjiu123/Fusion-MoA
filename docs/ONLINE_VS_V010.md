# Fusion-MoA 交接指南 · 在线服务与 v0.10 科研分支

**要找最新在线生产代码，直接看 [`cluster/`](../cluster/README.md)。** 想研究长程 Agent 在什么时候需要哪位专家，看 v0.10.1.1。想在自己的应用里按能力选模型、处理超窗请求，看 v0.10.2-unified。版本号只在各自的演进线上有意义。

## 两分钟读懂版本地图

| 开始前先问自己 | 代码入口 | 能拿到什么 |
| --- | --- | --- |
| 要给多个客户端稳定提供 API？ | [在线生产栈 · cluster](../cluster/README.md) | 双协议入口、多机选路、故障接管、加固的 Gateway 和多路 Claude Bridge、可选的超 1M 旁路、运维工具与 [C550 引擎补丁](../cluster/engine_patches/README.md)。 |
| 要测专家看不同证据会怎样？ | [SECCO 科研版 · v0.10.1.1](../versions/v0.10.1.1/README.md) | 已吸收冻结的 v0.10.0.1 观察、干预、随机化和预测底座。新增 M2-C1，可以固定执行者的历史，改变专家看到的证据。 |
| 应用已有入口，要自己控制超窗与模型分工？ | [合流桥接库 · v0.10.2-unified](../versions/v0.10.2-unified/README.md) | Python 进程内组合证据视图和通用超窗引擎。应用提供可信的租户策略、输入长度、负载水位与角色端点。 |
| 要学最小接口或复现旧逻辑？ | [Pioneer R1](../fusion_moa/) · [v0.9.4.8](../versions/v0.9.4.8/README.md) · [v0.9.4.5](../versions/v0.9.4.5/README.md) | 依次是极简 Python 框架、早期单 Gateway 快照和更早的候选版本。[历史评测](../benchmarks/terminal_bench_2_1/README.md)需按当时的时限和尝试次数解读。 |

**先分清两个决定。** 入口路由器决定由哪台机器接单。MoA 协作决定这次生成要不要请专家、给他们看什么。在线和科研 Gateway 都由 D12 承担最终回答与工具调用的生成，D16、D9、D13 只提建议。执行工具、把结果送回下一轮的是外部 Agent。统一库把最终生成者抽象为可配置角色。

## 十二项对照

| 维度 | 在线生产栈 `cluster/` | 科研版 `v0.10.1.1` | 桥接库 `v0.10.2-unified` |
| --- | --- | --- | --- |
| 1 · 核心目标 | 多机服务的可用性、吞吐和延迟 | 分离协作方式、证据和成本对任务的影响 | 让应用组合原生上下文、超窗读取和角色调度 |
| 2 · 负载均衡与高可用 | 前缀亲和、队列、在途预留和 KV 压力共同选路，支持探活与摘除 | 单 Gateway 绑定执行者与专家，便于固定实验条件 | 注册表筛选可用端点，入口高可用由宿主负责 |
| 3 · 协议与接管 | OpenAI Chat Completions、Anthropic Messages，七组模型路由可从主服务切到 Fusion | OpenAI 兼容入口、模型别名和可选 Claude Bridge | 适配两种消息格式，每次角色调用选定后至多派发一次 |
| 4 · Gateway 加固 | Opt2–Opt5 覆盖并发准入、断连取消、多模态处理，入口拥塞时可跳过隐式 MoA | 保留研究 Gateway 的协作预算、Compact 和 Recovery | 按角色检查窗口、输出预留和截止时间，宿主负责连接管理 |
| 5 · MoA 协作 | D12 写短 Memo，专家并行评审，D12 取舍 | D16、D9 独立提候选，D13 看 Memo 做评审 | 可选并行阅读、解卡规划、冲突核对和最终评审，四个钩子默认关闭 |
| 6 · 专家视图 | 评审围绕同一提案和选定证据 | 默认 `candidate_packet`，可换有预算的 `full_history` 或分工式 `static_shards` | 原生历史和虚拟片段都可生成有来源、受预算限制的角色视图 |
| 7 · 超 1M | 入口显式开启后，合格溢出可转给独立 HTTP 旁路 | 分片用于研究专家输入，不提供通用超窗接管 | 部署、租户、请求三级准入，显式调用后可走虚拟上下文 |
| 8 · 状态范围 | 对外按无状态 Token API 使用，客户端每次提交历史。内部仍有路由缓存和任务内管理状态 | 任务内记录决策、快照和试验分配，支持受控恢复 | 证据账本只活在本次请求内，跨请求记忆由应用负责 |
| 9 · 随机化与成本 | 运行指标用于调度和排障 | B0 同快照分支、B1 整题随机化、B2 未拟合的成功率与成本预测器 | 汇总角色上报的用量和耗时，缺失用量仍未知 |
| 10 · 硬件与引擎 | 可对接兼容引擎，示例依赖健康和负载指标，C550 补丁按需选用 | 离线可用模拟响应，真实试验要自备模型和评测环境 | 按能力配置异构端点，离线可注入 Python 函数 |
| 11 · 成熟度 | 当前服务实现，公开模板仍需本地配置和压测 | 已有实验工具和静态视图，尚无学习型路由权重、持久 M3 EGCM 记忆或 M4 RCHE / RSI 演化器 | 实验性集成库，返回缓冲结果，启动集群不会自动接入 |
| 12 · 何时选 | 要验证请求能否在故障时交付 | 要比较不同干预下的行为和代价 | 要给已有产品增加可控的超窗与能力路由 |

## 从共同父版到接口合流

下图表示能力来源。两条线可以分开运行，箭头表示代码或设计复用。

```text
v0.9.4.8 (single Gateway)
  |
  +-- cluster/ --> router + Gateway pool + Claude Bridge
  |                  |
  |                  +--> over1m_sidecar/ -------------------+
  |                       prepass / Map-Reduce / RLM         |
  |                                                          v
  +-- v0.10.0.1 (frozen) --> v0.10.1.1                v0.10.2-unified
       M1, M2-A/B0/B1/B2       |                      policy + roles
                               +--> M2-C1 -------------------^
                                    ledger / shards / views
```

### 在线请求如何交付

1. [入口路由器](../cluster/router/backup_router.py)识别 Kimi K3.1 Pro、Kimi K3、Kimi K3.2 Flash、GLM-5.3、DeepSeek Flash、Qwen4-35B-A3B 和 MiniMax M4。公开模板默认把兼容名称指向 Fusion。显式配置厂商主服务后，连接失败或特定错误码可触发接管。用 `X-Fusion-Backup` 判断实际路径，模型别名不能证明权重来源。
2. 走 Fusion 时，OpenAI 请求直接到选中的 Gateway，Messages 经 Claude Bridge 的对应别名到达同一路。示例中四个别名共用一座桥，仍有共同故障点。流式响应一旦向客户端提交，就不能换路重发。
3. [超 1M 旁路](../cluster/over1m_sidecar/README.md)默认关闭。打开 `OVER1M-RESCUE` 后，符合条件的输入溢出才进入旁路。四层保护依次是独立进程与资源限额、全池红黄绿水位、低优先级回环子请求、优先借用有余量的 D16。绿灯还可预留空闲重车道，红灯拒绝新救援。共享硬件仍可能影响前台延迟。
4. 排障时先从[监控面板](../cluster/ops/dashboard/README.md)看各路负载。若预期的专家调用没有发生，查路由日志的 `congestion_moa_skip`。若引擎空闲但请求仍排队，核对 Gateway 的 `/health`，它还能看到尚未进入引擎的请求。

### 科研实验究竟改了什么

例如，Agent 改过文件，随后测试报错。[`collective_context/`](../versions/v0.10.1.1/collective_context/) 从用户要求和已返回的工具交换构建 Evidence Ledger。Static Shards 按职责组织证据，D16 偏重实现与验证，D9 偏重探索与报错，两者都看状态和约束。切换 Expert Views 时，D12 的执行历史、Memo 和 D13 的评审输入保持原样。命令的词法分类只是提示，不能证明修改成功。

读实验结果时，先确认**随机分配的单位**。M2-A 的 `shadow` 只记录建议。M2-B0 从可恢复的同一快照分支，共用一次 Memo。M2-B1 的 Route-A 每次从头跑一整题，在预先指定的请求点介入，各次到达该点的历史可能不同。未到达、专家超时和缺失评分都要单列。整题对照不能直接当作同状态下的点级训练样本，专家改变措辞也不能证明 D12 采纳或任务成功率提高。

### 应用怎样接入统一库

由应用调用 [`UnifiedContextOrchestrator.handle()`](../versions/v0.10.2-unified/fusion_unified/coordinator.py)。示例原生上限为 1,048,576 tokens。窗内优先把原历史交给 `primary_writer`。超窗时按部署、租户、请求三级检查。部署默认关闭，配置的开关文件缺失或无效时拒绝超窗（**fail-closed**）。上层关闭时，请求不能越级开启。若要求每次请求主动选择加入，将租户的 `default_opt_in` 设为 `False`。随后还要检查大小、水位和模式。

[`CapabilityRoleRegistry`](../versions/v0.10.2-unified/fusion_unified/role_registry.py) 按优先级、上下文容量、输出预算和可用性为角色选端点。超窗路径可以预处理、分片归纳或按需检索，最后由 `synthesizer` 在有限窗口中作答。读取可能遗漏证据，模型的原生窗口没有变大。**同一请求只选一个超窗准入入口**，避免 HTTP 旁路和应用重复调度。

## 新同学的五分钟上手清单

### 1. 准备环境

从完整仓库根目录执行，使用 Python 3.10 和 Bash。首次安装需要包源或本地缓存。若平台缺少 LiteLLM 的预编译包，从源码安装还需要 Rust 工具链。Gateway 和 LiteLLM 分开安装，桥接测试会在子进程中加载真实回调，无需启动代理服务。

```bash
python3 -m venv .venv
python3 -m venv .venv-bridge
. .venv/bin/activate
python3 -m pip install -r cluster/gateway/requirements.txt \
  -r cluster/over1m_sidecar/requirements.txt -r versions/v0.10.1.1/requirements.txt
.venv-bridge/bin/python -m pip install -r versions/v0.10.1.1/adapters/claude_bridge/requirements.txt
```

### 2. 零 GPU 跑离线测试

在同一个终端继续。测试用本地夹具和模拟响应，无需权重、厂商凭据或在线集群。部分测试要能在本机回环地址监听临时端口。每条命令单独设置模块路径，避免同名 Gateway 包互相覆盖。

```bash
export PYTHONDONTWRITEBYTECODE=1
export FUSION_M1_BRIDGE_PYTHON="$PWD/.venv-bridge/bin/python"
python3 -B -m unittest discover -s tests -t . -v
python3 -B -m unittest discover -s cluster/router/tests -v
python3 -B -m unittest discover -s cluster/over1m_sidecar/tests -v
PYTHONPATH="$PWD/cluster/gateway" python3 -B -m unittest discover -s cluster/gateway/v0948_next/tests -v
R="$PWD/versions/v0.10.1.1"
PYTHONPATH="$R" python3 -B -m unittest discover -s "$R/v0948_next/tests" -v
PYTHONPATH="$R" python3 -B -m unittest discover -s "$R/tests" -v
U="$PWD/versions/v0.10.2-unified"
PYTHONPATH="$U" python3 -B -m unittest discover -s "$U/tests" -v
```

逐组确认结尾为 `OK`，留意是否有用例因缺依赖而跳过。离线通过说明所测控制流和接口符合预期，模型质量、吞吐、缓存命中率和尾延迟要在目标部署上另测。

### 3. 按目标做第一个练习

- **部署或排障** → 按[中文部署手册](DEPLOYMENT.zh-CN.md)从单路 D12 开始，再对照[负载均衡说明](LOAD_BALANCER.md)跟踪一次 Messages 请求的别名、选路和首帧提交。
- **长程 Agent 科研** → 读[科研版说明](../versions/v0.10.1.1/README.md)，从[专家视图测试](../versions/v0.10.1.1/tests/test_expert_context_gateway.py)核对哪两位专家的输入发生了变化。
- **集成超窗与异构模型** → 读[超窗设计与接口约定](OVER1M_AND_UNIFIED_MOA.md)，运行[统一库离线示例](../versions/v0.10.2-unified/README.md)，先确认原生请求成功、超窗关闭时返回 400，再绑定自己的角色端点。
