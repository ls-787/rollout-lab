# Rolloutstitch

Reassemble asynchronous reward scores across ranks and keep sampler padding and conflicted groups out of training.

恢复跨进程的异步评分顺序，排除补齐项并隔离整组冲突。

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python rolloutstitch.py join example.json example-results.jsonl --summary
```

To install just this tool from the repository, run the following in a virtual environment.

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git#subdirectory=rolloutstitch'
rolloutstitch --help
```

## Rejoin the scoring queue

```python
import json
from rolloutstitch import manifest, receipt, join

with open("example.json", encoding="utf-8") as f:
    request = json.load(f)
tasks = manifest(request)
replies = []
for rank in tasks:
    for task in rank:
        if task["padding"]:
            continue
        data = request["rows"][task["index"]]["payload"]
        replies.append(receipt(task["ticket"], data, {"reward": int(sum(data) > 10)}))

result = join(request, reversed(replies))
assert result["rank_masks"] == [[1, 1, 1], [1, 0, 0]]
assert [r["index"] for r in result["rows"]] == [0, 1, 2, 3]
```

The first two payloads are identical. Their group and slot identities keep them separate. For remote workers, generate a manifest and keep the payloads in your own transport.

```sh
python rolloutstitch.py plan example.json > tasks.jsonl
python rolloutstitch.py join example.json example-results.jsonl
```

### Before dispatch

- Give `run` a fresh ID that also identifies the scoring revision. Name the expected `metrics`. Supply `rows` in desired output order with a group string, integer `slot` and arbitrary finite JSON `payload`. Use unique slots from zero to `size - 1` for every group.
- `shards[rank][offset]` holds a zero-based row index or an explicit `{"pad": 0}` for a sampler repeat of index zero. Every primary index must occur once. Preserve explicit padding information from the sampler. Repeated draws that should count each need their own primary row.
- The manifest includes a ticket bound to run, assignment, slot, metric names and payload digest. It omits the payload. Identifiers and digests may still disclose information.

### At the scoring worker

Compute `receipt(ticket, actual_payload, scores)` at the point of scoring. Use the actual input to produce `observed`. Copying the expected digest from a manifest defeats the cross-check. Keep each row's metric keys intact. Null is an explicitly unavailable score and is distinct from a missing receipt. The rank masks only indicate assignment integrity. Apply a separate loss mask for unscorable answers.

### Before training

Read one receipt per JSONL line, or `-` for stdin. Identical retries are accepted. Conflicting scores, payload mismatches, invalid metric maps and missing primary receipts block the entire group, even if a later retry looks valid. Padding receipts are optional and reported separately. Compare `blocked` with the submitted jobs. An unknown ticket or malformed envelope aborts the join with exit 2. Exit 1 includes a partial report with only complete groups. Exit 0 means every primary group passed.

Sorting costs O(n log n) for n primary rows plus linear processing of payloads and receipts. Memory scales with assignments and diagnostics. Hashes use Python's compact sorted JSON encoding. They detect accidental mismatches, provide no authentication, and cannot identify an incorrect score attached to an otherwise valid receipt. Use a trusted worker and immutable payloads.

[Reproduce the Accelerate comparison](BENCHMARK.md).

## Background and tests

Accelerate describes split batches and the replication needed to even out sampler lengths. [Read the source context](https://huggingface.co/docs/accelerate/en/package_reference/torch_wrappers).

```sh
python -m unittest -v test_rolloutstitch.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
