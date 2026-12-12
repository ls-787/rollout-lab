# When dispatch time and policy age diverge

Replay 600 synthetic groups on one fixed schedule. Every tenth group takes 18–69 ticks, the remainder take 2–7. A trainer consumes six groups every seven ticks when data is available. The input rate can outpace it. Seed 318 fixes the durations and group sizes. One version step equals one completed update.

## Findings

| Rule | Threshold | Broadcast period | Trained | Dropped | Tail | Maximum age | Elapsed ticks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted | — | 1 | 600 | 0 | 0 | 33 | 710 |
| Drop by dispatch | 1 | 1 | 192 | 408 | 0 | 0 | 566 |
| Drop by dispatch | 2 | 1 | 372 | 225 | 3 | 1 | 566 |
| Drop by dispatch | 4 | 1 | 456 | 140 | 4 | 3 | 566 |
| Wait on in-flight | 2 | 1 | 600 | 0 | 0 | 90 | 1,196 |
| Wait on in-flight | 4 | 1 | 600 | 0 | 0 | 74 | 1,070 |
| Drop by dispatch | 4 | 3 | 456 | 140 | 4 | 5 | 566 |
| Drop by published step | 4 | 3 | 402 | 198 | 0 | 3 | 566 |

On this schedule, broadcasting every third update makes dispatch stamps optimistic. Replacing the stamp with the published step restores a three-update age ceiling under the drop rule. It also trains on 54 fewer groups. Waiting is a barrier for unfinished prompts. The finished backlog can still age, especially on a frozen input schedule without backpressure. [Full results including token counts](results.json).

## Releasing work only when there is space

Repeat each rule with a limit of 18 groups across running and ready. Release a slot when training selects a group or the scheduler drops it. Treat the recorded send times as lower bounds and keep the same service durations. The threshold in every row below is 4 with a broadcast on every update.

| Strategy | Capacity | Trained | Maximum age | Elapsed | Barrier wait | Delayed starts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Drop | Unlimited | 456 | 3 | 566 | 0 | 0 |
| Drop | 18 | 534 | 3 | 657 | 0 | 549 |
| Wait | Unlimited | 600 | 74 | 1,070 | 360 | 0 |
| Wait | 18 | 600 | 5 | 1,442 | 732 | 564 |

Backpressure changes which prompts survive. With the drop rule, limiting outstanding work saves 78 groups at a cost of 91 ticks. With the wait rule, it cuts maximum age but slows the run. The limit is an experimental dispatcher around the two scheduling predicates. Real inference times may change as concurrency changes.

## Control

The reference scheduler runs one tick at a time using SimPy. After checking the upstream file SHA-256, it parses and executes only two unchanged methods of [verl's V1 async dataloader](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/trainer/ppo/v1/streaming_dataloader.py#L1095-L1121), `_stale_terminal_keys` and `_has_enough_samples`, on a small state fixture. Both schedulers use FIFO with ID tie breaking. In the last scenario the fixture substitutes the published step for the prompt stamp. This is an experimental input convention.

All sixteen scenarios agree on complete batch membership and timing, drops with timestamps, and each group's dispatch, ready and training ages. Policyclock jumps between events. The control executes both decisions on a separate clock. This tests the selected sampler decisions, not the end-to-end distributed trainer.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
curl -fsSL https://raw.githubusercontent.com/verl-project/verl/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/trainer/ppo/v1/streaming_dataloader.py -o /tmp/verl-loader.py
python benchmark.py /tmp/verl-loader.py --verify
```

Tested on Python 3.13. The source digest and method names are pinned in the benchmark. For actual rate control, use the trainer's watermark, outstanding batch limits and measured production timings. A change in throughput can alter the future arrival schedule. No wall time or learning quality is predicted here.

## 中文摘要

同一批固定到达记录上，直接调用 verl 的两个调度判据，与事件驱动回放逐项比较。八种配置的批次、丢弃时刻及版本记录一致。每三次更新广播一次时，改用广播版本能压低最大滞后，也会减少可训练样本。增加总在途与待训练容量为 18 的生产端背压后，同一丢弃策略多保留 78 组，代价是总耗时增加 91 个模拟时间单位。
