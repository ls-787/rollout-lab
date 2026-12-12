# Endtrace

Compare token-level stop policies and recover training ranges from padded rollouts with tool spans.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python endtrace.py example.json --summary
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "reference_train_tokens": 8,
  "candidate_train_tokens": 3,
  "changed_rows": 2
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git#subdirectory=endtrace'
endtrace --demo
```

## Inspect a change before rebuilding the dataset

```python
import json
from endtrace import audit

with open("example.json", encoding="utf-8") as f:
    result = audit(json.load(f))
assert result["summary"]["lost"] == 5
assert result["rows"][2]["reference"]["train_ranges"] == [[0, 1], [2, 4]]
```

The proposed policy forgets a second EOS ID and a handoff marker. Both answers now appear incomplete. With incomplete samples excluded, the example loses five training positions.

### Where the stop occurs

```text
            offset 0        1         2         3       first excluded offset
turn-1             7        0 EOS     0 PAD     0 PAD   2
turn-2             5        8 start   9 stop    0 PAD   3
turn-3             3        0 tool    4         2 EOS   4
turn-4             3        3         3         3 cap   4
```

The unpadded length disambiguates the first row. The author mask disambiguates the third. The last row reaches its length limit and contributes zero positions under the reference rule.

### Import generation settings

Load the **effective** generation configuration after runtime overrides. For a Transformers model use `model.generation_config.to_dict()`. For a saved file use `json.loads(Path("generation_config.json").read_text())`. Pass the resolved response limit separately. The following uses the [pinned Qwen configuration](BENCHMARK.md).

```python
def import_settings(config, budget):
    return dict(
        pad=config["pad_token_id"],
        reference=dict(eos=config["eos_token_id"], limit=budget, drop_incomplete=True),
    )


settings = import_settings({"eos_token_id": [151645, 151643], "pad_token_id": 151643}, 16)
settings["rows"] = [dict(id="id-2", ids=[5, 151643, 151643], length=2)]
assert audit(settings)["rows"][0]["reference"]["end"] == 2
```

Preserve any extra token stops in `stops`. A backend that strips the stop before returning IDs needs a separate finish record.

## Trace format

- Top-level `reference` and optional `candidate` each accept `eos` as an ID or array, `stops` as named token sequences, and `limit` as the positive model-token budget. Provide at least one stopping rule. IDs must be nonnegative integers. The prefix `eos/` is reserved for automatic labels.
- In `rows` supply a unique string `id` and a completion-only `ids` array, including any right padding. Provide the top-level `pad` ID for padded arrays. Set `length` to the real length before padding. It is required whenever an array ends with the configured pad ID, even when that last token is genuine.
- The optional unpadded `model` mask uses 1 for model tokens and 0 for tool content. A zero breaks partial matches. Supply a single generation budget per row. Split independent calls before replay.
- An optional `reported` reason is checked against the reference. `stop` indicates a complete match, `length` a budget stop, and `open` neither. A complete match wins a tie with the budget. The earliest ending position wins. Concurrent matches are sorted longest first, then alphabetically.
- `include_stop` defaults to true. Disable it to remove the longest matching marker. `drop_incomplete` defaults to false. Enable it to clear training ranges on both length and open outcomes.

`end` is exclusive. Training ranges are zero-based, half-open offsets in the original completion. A changed row has a different reason, end or training ranges. A renamed marker alone does not count. Use `--check` to exit 1 for changes, trailing model tokens or disagreement with a reported reason. Invalid input exits 2. Use `-` for stdin.

## Reuse a compiled policy

```python
from endtrace import Policy

policy = Policy({"stops": {"end": [8, 9]}, "include_stop": False})
assert policy.replay([6, 8, 9], [1, 1, 1])["train_ranges"] == [[0, 1]]
```

The matcher uses a trie with failure links. Each scan is linear in input length plus sorting matches at the terminal position. Compilation stores suffix matches, which can be quadratic in the number of nested patterns. The CLI holds a whole request in memory. Use the API per row for streams. Exact token matching cannot recover stripped stops or emulate text rules that end inside a decoded token.

[Compare three model configurations](BENCHMARK.md).

## Background and tests

A closed TRL report on end-of-turn IDs inspired the single-ID regression scenario. [Read the source context](https://github.com/huggingface/trl/issues/7504).

```sh
python -m unittest -v test_endtrace.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
