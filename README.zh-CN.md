# Rollout Lab

[English](README.md) · [安装固定版本](INSTALL.md) · [兼容范围与版本变化](CHANGELOG.md) · [MIT](LICENSE)

漏掉一个停止标记，按幸存回答重算组内基线后，有效 token 的优势可能全部归零。沿回答 ID 从奖励追踪到最终掩码。

用 Python 3.9 或以上版本在本地运行示例。

```sh
git clone https://github.com/ls-787/rollout-lab.git
cd rollout-lab
python walkthrough.py
```

```console
With handoff marker -> without handoff marker
Kept tokens                             7 -> 4
Nonzero advantage, original group mean  5 -> 2
Nonzero advantage, survivor mean        5 -> 0
```

这是一个合成敏感性实验。按幸存回答重算基线属于反事实。非零优势的 token 数量不能证明梯度大小或训练收益。 [演示与接入说明](GUIDE.md)

## 用导出的回答定位故障

[接入 TRL 1.20.0 或 verl](INTEGRATION.md#中文接入) · [字段契约](INTEGRATION.md#what-leaves-the-training-process) · [逐步核对首屏的数字](GUIDE.md)

```sh
python integration.py example-trl.jsonl --id r583a9e50c929c262
```

这个文件来自另一次 CPU 训练，使用可控合成回答。指定回答得分 **1**，末尾没有 EOS 或 PAD，训练器把四个位置全部过滤了。同组另外两个回答得分为零，各自保留两个负优势 token，于是整组只剩一个方向。六条已记录优势复算后均吻合。

```text
原始事件与实际生成数 → 奖励与填充前的长度 → 回答掩码 × 工具掩码 → 逐条核对 → 本地回查
```

如果只有汇总指标，或缺最终掩码，严格导入器会列出缺项并返回 2。[没有掩码的公开数据还能分析什么](grposcope/BENCHMARK.md)。

## 按症状查找

| 遇到的问题 | 从这里开始 | 实验与局限 |
| --- | --- | --- |
| 组内奖励不同，仍无有效信号 | [Grposcope](grposcope/) | [对照实验](grposcope/BENCHMARK.md) |
| 一个样本占据大部分权重 | [Ratioglass](ratioglass/) | [对照实验](ratioglass/BENCHMARK.md) |
| 截断率突然升高 | [Endtrace](endtrace/) | [对照实验](endtrace/BENCHMARK.md) |
| 调整奖励权重后胜者变化 | [Rewardmixer](rewardmixer/) | [对照实验](rewardmixer/BENCHMARK.md) |
| 工作进程用了过旧样本 | [Policyclock](policyclock/) | [对照实验](policyclock/BENCHMARK.md) |
| KL 系数调节方向异常 | [Klpilot](klpilot/) | [对照实验](klpilot/BENCHMARK.md) |
| 删除答案后仍得到奖励 | [Rewardprobe](rewardprobe/) | [对照实验](rewardprobe/BENCHMARK.md) |
| 过滤后组数不足 | [Groupquota](groupquota/) | [对照实验](groupquota/BENCHMARK.md) |
| 分布式评分有重复或错位 | [Rolloutstitch](rolloutstitch/) | [对照实验](rolloutstitch/BENCHMARK.md) |
| 工具或超时边界处优势变号 | [Returnpath](returnpath/) | [对照实验](returnpath/BENCHMARK.md) |

## 单独安装与验证

在虚拟环境中从仓库根目录安装。命令自带合成样例，安装后可从任意目录运行。

```sh
python -m pip install ./grposcope
grposcope --demo
```

每个子项目独立安装，核心运行时只需要 Python 标准库。对照实验依赖另装。用 `python verify.py` 跑离线测试。在临时虚拟环境中运行 `python smoke.py --install`，会安装所有命令并从空目录验证输出与失败路径。

反馈问题时请注明版本、预期结果与最小合成输入，去除密钥和私人记录。提交修复请附回归测试。
