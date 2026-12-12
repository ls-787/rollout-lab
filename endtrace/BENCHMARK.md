# Right padding and multiple stop IDs

Three public generation configurations supply the actual EOS and PAD identifiers. The test deliberately manufactures early suffixes and padding. It never downloads a model.

| Configuration | EOS IDs | PAD | Reason changes if only first EOS is used | False stops scanning through padding |
| --- | --- | ---: | ---: | ---: |
| [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/generation_config.json) | 151645, 151643 | 151643 | 251 | 120 |
| [Phi 3.5 Mini Instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct/blob/2fe192450127e6a83f7441aef6e3ca586c338b77/generation_config.json) | 32007, 32001, 32000 | 32000 | 310 | 106 |
| [SmolLM2 135M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/generation_config.json) | 2 | 2 | 0 | 113 |

Each row represents 640 fixtures from the same seeded generator. Sequence lengths range from 1 to 32 before padding to 36. Three of four fixtures insert a random valid stop ID at a random position. A hard limit of 24 applies. Retain stop tokens and drop incomplete outputs. A stop on the final allowed token takes precedence.

The independent control calls [Transformers' EosTokenCriteria and MaxLengthCriteria](https://huggingface.co/docs/transformers/en/internal/generation_utils) for every prefix. With valid lengths supplied, **all 1,920** first boundaries, reasons and retained counts match. The two columns simulate separate mistakes while replaying the exact same arrays. SmolLM2 is a negative control for the first one. The loss of 4,418 retained positions in the first scenario follows directly from the incomplete-output rule. [Results](results.json).

## Where to use this

Keep the online criteria for generation. At export time, preserve lengths separately if PAD is an EOS ID. During offline replay use Endtrace to locate which training masks change when switching configurations. These fixtures provide no estimate of the frequency of such failures in a deployed server. Multi-token overlaps and author boundaries are tested separately with 400 randomized comparisons against direct suffix enumeration.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
python benchmark.py --verify
```

Reproduced on Python 3.13 with CPU tensors.

## 中文摘要

读取三份真实模型配置中的结束和填充 ID，在构造的 1,920 条序列上对照 Transformers 的停止判据。按有效长度处理时，边界、原因及保留数量全部匹配。若扫描到填充区，339 条未完成序列会被算成正常停止。
