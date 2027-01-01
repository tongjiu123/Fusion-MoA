# Fusion-MoA v0.10.1.1 · SECCO 研究版

**Research snapshot · M2-C1 / P0**。这个版本研究一个具体问题：在不改变 D12 执行历史的前提下，给两位只读专家看不同的证据，会怎样改变他们的建议、任务结果和成本？

本目录吸收了冻结的 v0.10.0.1 研究底座和 Independent Candidate 路径，可以独立运行离线测试。多机服务看 [cluster](../../cluster/README.md)，要把证据视图与通用超窗、能力路由接到自己的应用，选 [v0.10.2-unified](../v0.10.2-unified/README.md)。另见[全仓版本地图](../../docs/ONLINE_VS_V010.md)。

## 从一轮请求读懂代码

外部 Agent 发送历史与工具定义，Gateway 按策略决定是否咨询。D12 写短 Memo，D16、D9 依据真实观察独立提出候选，不预读 Memo。D13 评审 Memo。只有 D12 能生成最终回答或原生工具调用。工具由外部 Agent 执行，返回结果后才成为下一轮证据。

| 阶段 | 入口 | 已实现的能力与限制 |
| --- | --- | --- |
| M1 · Protocol | [Gateway](fusion_terminal_server_v01001.py) · [Claude Bridge](adapters/claude_bridge/) | OpenAI Chat Completions 与可选协议桥。保留旧别名，当前别名为 `fusion-moa-v01011-general` 和 `fusion-moa-v01011-solo-d12`。入口及包名沿用历史名称，版本看 `/health`。 |
| M2-A · Observation | [contracts](collective_research/contracts.py) · [observer](collective_research/observer.py) · [offline](collective_research/offline.py) | 记录 DecisionState、动作、调用和外部反馈。`FUSION_COORDINATION_MODE` 默认 `off`，`shadow` 记录固定策略建议但不执行，`on` 会被拒绝。 |
| M2-B0 · Controlled intervention | [快照与分支](controlled_intervention/README.md) | 在可恢复的同一决策点共享一次 Memo，隔离运行四个分支。合成例子覆盖文件、SQLite 已提交状态及原生检查点，不恢复任意进程内存。 |
| M2-B1 · Route A | [试验协议](randomized_trial/protocol.py) · [控制器](randomized_trial/controller.py) · [环境验证](qualification/) | 在独立的整题试验间随机排列无候选、仅 D16、仅 D9、两者都有四个条件。默认在第 2 个不同的带工具请求介入，可预注册多个咨询点。各次历史和 Memo 可不同，未到达、未送达和未评分需分别保留。 |
| M2-B2 · Progress / cost | [两动作预测原型](progress_cost_research/README.md) | 可离线拟合成功概率和后续 Agent 耗时，缺失标签不补零。没有随附权重，没有接入在线选路。整题对照不能直接充当点级随机训练数据。 |
| M2-C1 · Expert views | [Ledger](collective_context/ledger.py) → [Shards](collective_context/shards.py) → [Views](collective_context/views.py) → [接入点](v0948_next/gateway_integration.py) | 从当前请求的用户要求和已返回工具交换构建证据账本，按职责静态分片，仅改变 D16、D9 的用户消息包。 |

三种视图都保留最近一批已返回的工具结果。默认 `candidate_packet` 沿用父版。另两种共享相同的额外证据字符预算，`full_history` 从最近的交换向前选取，`static_shards` 让 D16 看实现、D9 看探索，两者都看状态和约束。可在 [评审配置](proposal_review_profiles.json) 的本地副本中添加顶层字段 `"candidate_context": {"view": "static_shards"}`，启动时用 `FUSION_REVIEW_CONFIG` 指向副本。视图构建失败会退回默认包。

[离线分析](collective_context/analysis.py) 可描述单次试验、汇总矩阵或重建视图。词法重合无法证明专家建议被采纳。这里没有训练好的协作路由器、跨任务持久记忆（M3 EGCM）或递归演化器（M4 RCHE / RSI）。历史成绩不能当作本版效果。

## 零 GPU 测试 · Offline quickstart

以下命令从本目录运行，适用 Python 3.10。首次安装从包源或本地缓存获取依赖。LiteLLM 使用单独环境，平台没有预编译包时可能需要 Rust 工具链。测试阶段无需模型、密钥、Docker 或在线服务。

```bash
python3 -m venv .venv
python3 -m venv .venv-bridge
. .venv/bin/activate
python3 -m pip install -r requirements.txt
.venv-bridge/bin/python -m pip install -r adapters/claude_bridge/requirements.txt
export FUSION_M1_BRIDGE_PYTHON="$PWD/.venv-bridge/bin/python"
export PYTHONDONTWRITEBYTECODE=1
python3 -B -m unittest discover -s v0948_next/tests -p 'test_*.py' -v
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
```

Bridge 测试加载真实 LiteLLM 回调并禁止出网。观察器测试在独立进程中比较本版默认、off、shadow 的请求和响应。发布包不依赖外部归档，也不验证与未发布快照的逐字节一致性。

想看一次完整的合成实验，可执行下面两行。输出目录必须是新的。检查输出的 `synthetic_only` 和 `branches`，应分别为 `true` 和 `4`。模型响应由夹具提供。

```bash
mkdir -p runs
python3 -B -m controlled_intervention.synthetic --output runs/b0-demo --seed 19
```

## 启动本地网关 · Gateway

先激活上面的 Gateway 环境。按[环境模板](config/baseline.environment.template.json)核对四个兼容端点和模型 ID，环境变量可覆盖模板。以下示例只监听回环地址，启动网关不会启动模型。

```bash
bash run_gateway.sh config/baseline.environment.template.json
# 在另一个终端确认 version 为 v0.10.1.1
curl -fsS http://127.0.0.1:19125/health
```

- 实际推理需要自备后端。可选 Claude Bridge 默认在回环端口 19127 监听，使用兼容别名 `fusion-moa-v01001-general`。网关不提供 `/v1/responses`。
- [Route-A 模板](config/m2b1-route-a.preregistered.template.json)用于登记实验。外部 [run_cpu](randomized_trial/run_cpu.py) 即使使用模拟模型也需要 Python 3.11+（`tomllib`）、Docker、任务镜像、Claude Code 和 Harbor。`--runtime` 指向自备的 `venv-gateway/`、`venv-bridge/`、`venv-harbor/`、`harness-python/` 和 `verifier-deps/` 的父目录。真实试验须同时指定 `--execute-pilot` 与 `--model-profile`，后者只允许改绑基准端点。
- 轨迹、快照和原始评分应留在本地。完整专家输入输出采集 `research_capture.expert_io` 默认关闭，启用后会记录原文。
