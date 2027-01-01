# M2-B0 Controlled Intervention Infrastructure

2026-10-18 · Fusion-MOA v0.10.0.1 · **外部研究工具，不是生产On策略**。

本阶段已实现受控分支与合成环境的实际执行闭环。当前已验证的恢复后端是**可信、文件受限工具的本地目录＋SQLite已提交状态＋原生检查点文件**。它不是容器/进程内存快照，也不代表已实现stock Claude Code/Harbor中途恢复。

## 数据流

```text
外部预注册任务/请求点 → Harness停止工具并导出原生handoff
    → capture_snapshot：工作区、原生状态、有效请求、Gateway任务状态/配置
    → registration.json：在生成Memo、看到分支结果之前注册
    → 一次D12共享Memo → 完整区组随机排列四臂
    → 每臂独立恢复 → 私有单点成员分配 → 原Harness继续工具循环
    → 固定外部Verifier → 每attempt一份结果 → 按group/block导出
```

`NO_COLLABORATION`在本协议表示**目标决策点无专家，但仍有同一份Memo**，不是无Memo裸D12。后续固定为继承的`auto`；它仍可能触发原Panel或Compact，因此不表示整个后续轨迹都没有专家。

## 快速复现（CPU合成，不使用GPU）

从版本根目录执行，输出目录必须不存在：

```bash
mkdir -p runs
python3 -B -m controlled_intervention.synthetic --output runs/fusion-b0-example --seed 19
python3 -B -m controlled_intervention.dataset \
  --block runs/fusion-b0-example/block \
  --output runs/fusion-b0-example/export-again.json
```

合成Harness恢复真实文件、SQLite和cursor，执行`write_total`工具；独立Python进程读取产物评分。D12/专家响应是MockTransport，**不是模型能力结果**。默认四臂都能完成，测试不故意制造“专家救活solo”的假增益。

`--fault agent_timeout / verifier_timeout / harness_error / replay_only / memo_failure`为预先设定的故障样例，不根据运行结果选臂。Memo失败会保存注册和已知成本并停止，不为各臂补新Memo。输出、分支结果与导出文件均不覆盖已有文件。

## 文件及API

| 文件 | 职责 |
|---|---|
| contracts.py / schemas/b0-v1.schema.json | 注册、协议、资源、快照、共享Memo、Assignment、Block、外部结果与分支合同 |
| workspace.py | capture_snapshot / read_snapshot / restore_snapshot |
| session.py | 导出/恢复Gateway任务状态，生成一次共享Memo，私有单点分配 |
| runner.py | 完整区组执行、预算、取消、外部Verifier及结果保存 |
| native.py | 可选已具备checkpoint能力的原生命令适配器、私有鉴权模型入口 |
| dataset.py | 数据完整性、降敏导出、分组划分；没有训练/效应估计器 |
| synthetic.py / fixture_verifier.py | 合成原生cursor/工具环境与独立评分程序，仅验收使用 |

核心Python接口：

```python
configuration = export_configuration(source_orchestrator)
gateway_state = export_task_state(source_orchestrator, identity)
capture_snapshot(destination, workspace, native_checkpoint_dir, next_request,
                 gateway_state, configuration, protocol, resource_inventory,
                 environment_id, harness_adapter)
plan = await run_block(snapshot_dir, new_output_dir, qualified_driver, client_factory)
```

这些函数不替外部Harness创建原生检查点。调用方必须在预定请求点先暂停工具与主循环，导出有效的native checkpoint；原生状态文件非空不等于已经能恢复。

`run_block`默认拒绝真实模型域；未来真实试验还需显式`live_model_authorization=True`。这不是本轮已经获得的GPU授权。synthetic域必须使用离线MockTransport；真实域拒绝MockTransport误标。

## 环境恢复边界

- 要求声明完整资源清单、无在途工具、quiescent。只检查声明的目录与资源，不扫描全机。
- 复制普通文件内容、mode和时间；分支独立文件，不使用共享硬链接。
- SQLite经私有暂存副本备份已提交状态，包含WAL中已提交内容并保留WAL模式；不直接打开原数据库以免改写其SHM。
- **不保存连接内未提交事务、锁、程序堆内存、活进程、外部数据库、网络服务或其他外部副作用**。这些不是“复制聊天记录”能恢复的。需要此类状态时当前后端拒绝或必须先由原生适配器正确处理，不能谎报quiescent。
- 不支持符号链接、硬链接、特殊文件、setuid/setgid或native-state中的未适配SQLite。未声明数据库也拒绝。不是通用OS/容器快照；UID/GID、ACL/xattr、内核状态等不在恢复保证内。
- 原目录不被修改；只清理本次独占创建、失败的输出目录。不会覆盖用户已有快照或结果。

本地目录分支隔离不是恶意Bash的安全沙箱。若原Harness提供任意终端、容器或远程执行，必须先有相应sandbox/volume/process恢复及清理适配。本轮没有把`external_harness_sandbox`伪装为已支持。

## 单点分配与公共接口边界

八个集合均可表示：∅、D16、D9、D13、D16+D9、D16+D13、D9+D13、Full。最小协议只运行前述四臂。

成员集合在本地`Assignment`中冻结；只有Runner持有的进程内能力可创建PrivateSession。生产Gateway不导入本包，没有新增HTTP assignment接口，生产Off/Shadow与On拒绝语义不变。

私有session只覆盖继承的`_consult_review`，复用已有review_packet/collect_candidates/review_guidance。目标点临时进入原direct-review路径，随后固定auto。一次请求重试、恢复或取消不会重新分配专家。D12仍唯一生成最终text/native tool_calls；工具执行仍由外部Harness完成。

保存/恢复Compact、Episode、首次Panel标记、Soft Stall位置、ledger、计数及可关联的observer历史；每臂新task/attempt身份和日志。HTTP客户端与锁不被deep-copy。

首请求必须匹配已捕获历史/工具/参数；后续只允许历史和不透明身份演进，模型、sampling、工具与预算保持固定。协议不一致会记录，不靠删掉上下文通过检查。

共享Memo生成使用同一继承代码、关闭preflight所有reviewers、不执行D12最终动作；只接受已完成的Memo。各臂获得相同Memo及`120s - 共享Memo耗时`的相同残余辅助预算；外部Agent剩余时限也扣除这次共同Memo耗时。Memo实际调用成本按block只记一次，不在四臂重复虚记。

## NativeCommandDriver（需要已有资格，不是stock CLI恢复实现）

此适配器真正提供命令调用和模型通道，但**不能让本来没有checkpoint能力的程序突然支持恢复**。

- 仅为已验证、可信、文件受限工具的native driver使用；需要qualification_ref及明确能力声明。这些声明不是自动证明。
- 私有模型入口临时绑定127.0.0.1、每分支不同Bearer token、所有HTTP路径鉴权，无分配/修改接口。
- 子进程获得FUSION_MODEL_BASE_URL、FUSION_MODEL_API_KEY、FUSION_NATIVE_STATE、FUSION_REQUEST_FILE、FUSION_RESUME_RECEIPT；HOME和TMPDIR只指向该分支私有目录，不改变Mac或父进程环境，也不继承其他API密钥。
- 原生driver需写入绑定snapshot_id和预注册请求序号的resume receipt，并确认继续原检查点、进入工具循环、限制副作用。stdout/stderr与receipt保留为私有文件。
- 取消/超时仅清理本适配器创建的进程组。它不是Docker/PBS/远程进程管理器，不能因此声称已清理容器内或远端孤儿进程。
- 私有HTTP支持JSON和缓冲式最终SSE。工具流遵守原Gateway的缓冲边界；完整Claude桥首包/长时流式行为尚未真实验证。无工具的Mock流式调用明确拒绝，避免继承流式客户端绕过Mock访问网络；普通B0合成复现使用非流式调用。

真实Claude/Harbor资格、容器恢复和官方评分适配仍是B1前置缺口，见B1计划。

## 数据与结果

完整区组每臂各一次，以固定seed随机排列运行次序。slot的边际分配概率=1/K，无放回条件概率=1/(K-index)，每臂inclusion=1。这不是四个独立任务，也不是独立伯努利抽样。

Assignment与真实dispatch/候选完成分别记录。超时专家仍属于原assigned集合；不能事后用成功返回的成员替换treatment。

证据分别存放：M2-A observational event、shadow_action、B0 information_injection、executed_intervention、独立external outcome。只回放模型消息而不继续环境执行的样例明确标information_injection。

一个attempt只有一个外部结果。Verifier读取实际产物，不能看到成员分配/Memo的环境变量。Agent超时仍可由Verifier评分；Verifier缺失/失败/超时不会补零。Agent预先写下的评分文件不会被当成新外部反馈。

导出保留预注册缺失臂、assignment/dispatch/completion、nullable成本、state/config/Memo引用及group_split_key。意见正文、配置端点和private路径不进入默认学习导出。按group_id划分，相关snapshot/block/branch不能跨train/validation/test。

`eligible_*`仅是数据合同的必要条件，不是因果可识别性的充分证明；synthetic域永远不进入真实模型训练。B0没有拟合V、I或Router，也未实现M3/M4。

快照包含私有原文、工作区和native state，必须留在授权归档内。不要把用户home/认证目录直接作为native state，也不要把私有capture直接上传GitHub。
