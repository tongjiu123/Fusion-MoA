# M2-B2离线两动作原型 · 2026-10-26

实现了真实梯度更新、预测和JSON保存/加载，但**本轮没有运行fit、没有权重artifact、没有实际学习效果结果**。该模块不导入Gateway或LLM客户端，不执行路由；生产On不变。

仅Python标准库，无新依赖。动作是NO_CANDIDATE/D16_D9_CANDIDATE；每动作分别有logistic+BCE成功头与softplus+缩放MSE未来Agent秒数头。特征均值/尺度、缺失位来自训练输入；无标签的预测头为None。没有默认λ、可信度阈值或自动分发。

## 接口

```python
from progress_cost_research import fit, predict, save, load
from progress_cost_research.features import FEATURE_NAMES, from_decision_state

# future_rows必须是未来准备好的点随机化训练split，不是当前整题消融。
# 步数、学习率和正则项需要在正式训练配置中显式给出。
model = fit(future_rows, FEATURE_NAMES,
            steps=steps, learning_rate=learning_rate, l2=l2)
estimates = predict(model, features)
```

训练行字段：`attempt_id, group_id, action, features, reward, future_agent_seconds, cost_complete, evidence_scope='point_randomized'`。每attempt一个预定点；group_id用于任务家族/实例划分，不进入特征。字符串声明不能证明随机化，原始外部实验协议负责来源。整题/观察数据不能冒充点级标签。

`reward=None`、成本缺失或仅下界均不补0。cost_complete=False不用于成本拟合。接口返回每动作成功概率、未来秒数与支持数；没有数据的动作/头保持未知，不会被默认为便宜或失败。

本头的cost_complete只针对未来Agent wall秒数；D13 token用量缺失不等于已观察的完整Agent时间也缺失。

## CLI（仅离线）

- `python -m progress_cost_research features --state decision_state.json`：读取已有状态，输出数值视图。可选`--messages`读取同一决策前的OpenAI或原生Claude消息，以及`--remaining-agent-seconds`提供当时外部预算。
- `python -m progress_cost_research fit --rows TRAIN_SPLIT.jsonl --output MODEL.json --steps N --learning-rate LR --l2 L2`：显式拟合，不自动选数据或调参，不覆盖旧模型文件。
- `python -m progress_cost_research predict --model MODEL.json --features FEATURES.json`：只输出两组估计，不选择动作/接入服务。

当前没有可推荐的训练命令参数或已训练模型。以上是调用接口，不代表已有适合训练的干预数据。

## 特征与验证边界

只读M2-A现有结构状态和决策前消息；精确重复只计已有返回结果的调用，不将计划当执行。工具错误只用显式is_error，不做关键词判定；缺字段保持未知，prior_model_errors不冒充工具错误。缺失特征有统计插补/缺失位，**缺失标签没有插补**。

已做语法与固定系数前向算术核对（如零logit为0.5）；未执行优化器、未训练真实或合成数据，收敛/校准/泛化/真实策略效用均未验证。没有新增测试套件或训练接口外的审计系统。

实验边界见[研究版说明](../README.md)。此标准两头模型是第一轮baseline，不因文件存在就宣称实现了完整长程信用分配算法。
