# When the scorer finishes out of order

[Accelerate's BatchSamplerShard](https://github.com/huggingface/accelerate/blob/v1.16.0/src/accelerate/data_loader.py) partitions a PyTorch sequential sampler among 2, 3 or 4 ranks. We exercise both values of `split_batches` and `even_batches` on six source sizes from 8 through 164. The batch size is 12 and each prompt group has four completions. Sequential ordering gives a known reference for marking real and padded positions.

## Observations across 72 layouts

| Quantity | Count |
| --- | ---: |
| Primary assignments | 4,896 |
| Additional sampler padding assignments | 384 |
| Misplaced sentinel scores if taking the first N shuffled arrivals | 4,809 |
| Positions aligned by the ticket join | 4,896 |
| Identical retries absorbed | 72 |
| Groups quarantined during the separate fault pass | 144 |

Each scorer emits the source index as a sentinel metric. Under seed 12 we shuffle all responses including padding, replay one identical response per layout and compare the restored sentinel array with the exact source order. The sum of rank-local masks also equals the true dataset size in every run.

The negative control discards the assignment mapping and zips shuffled arrivals to source order. **This is an intentionally broken application pattern.** Accelerate handles standard synchronous collection. The extra risk arises when scoring is detached from that ordering. In a second pass, we remove the primary response for row 0 and send incompatible retries for row 4. Precisely the two affected groups are blocked in each layout. [Results](results.json).

## Reproduce

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
python benchmark.py --verify
```

The reference ran with Python 3.13 on CPU. The test runs the actual sampler per rank within one process. It simulates the transport reordering and does not measure network reliability or launch a distributed job. The sequential reference pinpoints padding precisely. Production shuffles and sampling with replacement need explicit origin metadata.

## 中文摘要

使用真实 Accelerate 分片器构造 72 种分片布局，把补齐项和主样本一起乱序返回。全部 4,896 条主样本得以按原始顺序恢复。第二轮注入缺失与冲突后，仅隔离每种布局中受影响的两个组。直接按乱序结果拼接是故意构造的错误用法。
