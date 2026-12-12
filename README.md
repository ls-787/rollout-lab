# Online RL and rollout quality

**在线强化学习与采样质量** · [MIT](LICENSE) · Python 3.9+ · Standard library at runtime

**Which rollouts still change the update?** Inspect completion groups, masks and rewards before spending another training run. The command-line tools work on local traces and ship with independent reference experiments.

在追加训练预算前，用本地轨迹检查采样组、掩码和奖励。每个工具可单独安装，基准脚本另列可选依赖，运行日常诊断无需加载模型权重。

## Choose a tool · 按场景选择

| Project | Use it to… | 使用场景 |
| --- | --- | --- |
| [Grposcope](grposcope/) · [Evidence](grposcope/BENCHMARK.md) | Trace group-relative reward signal through tool masks, truncated completions and missing scores. | 按采样组定位截断、工具掩码和缺失评分造成的信号变化。 |
| [Ratioglass](ratioglass/) · [Evidence](ratioglass/BENCHMARK.md) | Compare rollout correction caps by effective sample size, retained support and changes in normalized weight. | 对比重要性权重裁剪与丢弃，找出满足有效样本量及覆盖要求的阈值。 |
| [Endtrace](endtrace/) · [Evidence](endtrace/BENCHMARK.md) | Compare token-level stop policies and recover training ranges from padded rollouts with tool spans. | 复核多结束符、填充和工具区间对停止边界与训练掩码的影响。 |
| [Rewardmixer](rewardmixer/) · [Evidence](rewardmixer/BENCHMARK.md) | Find exactly where a reward weight changes the winning answer and compare two sparse GRPO aggregations. | 求出各候选回答可排第一的权重区间，检查归一化顺序与评分缺失造成的变化。 |
| [Policyclock](policyclock/) · [Evidence](policyclock/BENCHMARK.md) | Replay asynchronous rollout age and separate lag from broadcasts, generation and the finished queue. | 分解权重广播、采样与排队造成的版本滞后，比较等待和丢弃策略。 |
| [Klpilot](klpilot/) · [Evidence](klpilot/BENCHMARK.md) | Replay KL controllers and identify individual responses that reverse a penalty adjustment. | 复算 KL 惩罚系数路径，定位让控制器调节方向改变的具体回答。 |
| [Rewardprobe](rewardprobe/) · [Evidence](rewardprobe/BENCHMARK.md) | Test text and token rewards under controlled edits, catch batch dependence and shrink failing suffixes. | 用可控变体测试奖励函数，检测批次依赖并缩减失败样例。 |
| [Groupquota](groupquota/) · [Evidence](groupquota/BENCHMARK.md) | Estimate how many full generation rounds will collect a target number of variable-reward prompt groups. | 对比三种采样假设，估计收集足量非恒定奖励组所需的轮数与回答预算。 |
| [Rolloutstitch](rolloutstitch/) · [Evidence](rolloutstitch/BENCHMARK.md) | Reassemble asynchronous reward scores across ranks and keep sampler padding and conflicted groups out of training. | 恢复跨进程的异步评分顺序，排除补齐项并隔离整组冲突。 |
| [Returnpath](returnpath/) · [Evidence](returnpath/BENCHMARK.md) | Reconstruct GAE across tool observations and trace sign reversals caused by timeout handling or discount clocks. | 重建工具交互轨迹的广义优势估计，检查截断和折扣时钟造成的符号反转。 |

## Run one example · 快速上手

```sh
git clone https://github.com/ls-787/rollout-lab.git
cd rollout-lab/grposcope
python grposcope.py example.jsonl --size 2 --summary
python -m unittest -v
```

Each directory is a complete Python distribution with a command, importable module, sample input, documentation and local tests. Run `python -m pip install .` inside the chosen directory to install only that tool. Direct Git installation commands are in the individual READMEs. There is no PyPI release requirement.

每个目录都可独立使用。可直接运行示例，也可以在所需的子目录内执行 `python -m pip install .`。所有示例均使用合成数据，运行时无需 API 密钥。

## Follow one batch · 追踪同一批样本

Run `python walkthrough.py` from the repository root. Follow a batch from out-of-order scores through two stopping policies to the surviving group-relative coefficients. [Read the worked example and experiment map](GUIDE.md).

从仓库根目录运行 `python walkthrough.py`。评分先乱序返回，接着比较两种停止配置，最后检查哪些回答仍保留正向或负向信号。示例无需网络和模型。各工具的 **Evidence** 页面列出实测数据、复现方法和限制。

## Reproduce, report, contribute

From the repository root, run `python verify.py` to execute every project's test suite in a separate process. Each project links to the upstream documentation or discussion that shaped its design. These are independent implementations. A reported issue is a useful test scenario even after its upstream fix.

When reporting a failure, include the tool name, Python version, expected result and a minimal synthetic example. Remove credentials, personal data and private conversation content. New behavior should include a regression test and a stated boundary.

[MIT license](LICENSE) · Copyright © 2026 ls-787
