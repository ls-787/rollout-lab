# Rollout Lab

[中文](README.zh-CN.md) · [Install a pinned version](INSTALL.md) · [Compatibility and changes](CHANGELOG.md) · [MIT](LICENSE)

A missing stop marker can leave a GRPO group with no nonzero advantage after recentering. Trace the affected completions from reward collection to the final mask.

Run the local example with Python 3.9 or later.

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

This is a synthetic sensitivity test. Recomputing the mean over surviving completions is a counterfactual. These token counts cannot establish gradient magnitude or training gains. [Walkthrough and integration](GUIDE.md)

## Trace one answer in an actual trainer export

[Instrument TRL 1.20.0 or read a verl batch](INTEGRATION.md) · [Review the data contract](INTEGRATION.md#what-leaves-the-training-process) · [Reproduce all three counts](GUIDE.md)

```sh
python integration.py example-trl.jsonl --id r583a9e50c929c262
```

In this separate CPU run with controlled completions, that answer scored **1**. It ends without EOS or PAD, so TRL excluded all four of its tokens. Its two siblings each scored zero and kept two tokens with negative advantage. The group now contributes only one sign. The comparison replays all six logged advantages with zero mismatches.

```text
source event + actual generation width → reward and unpadded length
                                      → completion mask × tool mask
                                      → per-answer evidence → private source lookup
```

Missing the final mask or event identifiers? The strict importer lists missing fields and exits 2. [What a public trace with no mask can tell you](grposcope/BENCHMARK.md).

## Find the failure

| What went wrong? | Start with | Reproduce |
| --- | --- | --- |
| Group rewards vary but active tokens disappear | [Grposcope](grposcope/) | [Comparison](grposcope/BENCHMARK.md) |
| One importance weight dominates | [Ratioglass](ratioglass/) | [Comparison](ratioglass/BENCHMARK.md) |
| The clipped completion ratio rose | [Endtrace](endtrace/) | [Comparison](endtrace/BENCHMARK.md) |
| A new reward weight flipped the winner | [Rewardmixer](rewardmixer/) | [Comparison](rewardmixer/BENCHMARK.md) |
| A worker trained on stale samples | [Policyclock](policyclock/) | [Comparison](policyclock/BENCHMARK.md) |
| The KL coefficient moved the wrong way | [Klpilot](klpilot/) | [Comparison](klpilot/BENCHMARK.md) |
| An empty answer still earns a bonus | [Rewardprobe](rewardprobe/) | [Comparison](rewardprobe/BENCHMARK.md) |
| Filtering left too few trainable groups | [Groupquota](groupquota/) | [Comparison](groupquota/BENCHMARK.md) |
| A distributed scorer returned duplicates | [Rolloutstitch](rolloutstitch/) | [Comparison](rolloutstitch/BENCHMARK.md) |
| Advantages flipped at a tool or timeout | [Returnpath](returnpath/) | [Comparison](returnpath/BENCHMARK.md) |

## Install only the tool you need

From the checkout root, in a virtual environment. The command includes its own synthetic input and runs from any directory.

```sh
python -m pip install ./grposcope
grposcope --demo
```

Every project is independently installable and uses the Python standard library at runtime. Benchmark packages are optional. Run `python verify.py` for the offline suites. In a disposable environment, `python smoke.py --install` installs every command and checks results and failure paths from empty directories.

For a bug report include the version, expected result and a minimal synthetic input. Remove secrets and private transcripts. Add a regression test when contributing a fix.
