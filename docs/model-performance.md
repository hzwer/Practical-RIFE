# Benchmark protocol and reproduction

The [README model table](../README.md#models-and-sampled-performance) reports
five representative models, plus FFmpeg MCI search16 and the original paper
RIFE as baselines. Each method uses the same 64 cases per domain.

## Protocol

| Domain | Resolution | Prediction |
|---|---|---|
| Vimeo | 448×256 | Frames 1 and 3 → frame 2 |
| Vimeo7 | 448×256 | Frames 1 and 7 → frame 4 |
| ATD | 960×540 | Frames 1 and 3 → frame 2 |

Settings: **CPU, four threads, FP32, scale 1, t=0.5, no TTA**.
Inputs are zero-padded to a multiple of 128 and predictions are cropped back
to the original resolution. Predictions are rounded and clamped to RGB uint8.
LPIPS uses AlexNet v0.1, RGB in `[-1, 1]`, with no resizing.

Mean LPIPS is the arithmetic mean of the three domain scores. Mean latency
covers 192 model forwards after two warmups per input shape; it excludes
weight loading, input preparation, LPIPS and file writing. Latency depends
on hardware and libraries; CPU and GPU timings should be compared separately.
FFmpeg uses AOBMC/EPZS, bilateral estimation, 16-pixel blocks and search range 16,
with YUV444 processing and one filter thread. Its pair latency includes process
startup and internal RGB/YUV conversion; neural timings cover model forwards.
The paper RIFE uses the author's checkpoint and original three-stage model with
its context/refinement network; it is distinct from Practical-RIFE versions.
Both baselines were measured on all 192 current inputs; older 128-case results
are excluded. The author's paper checkpoint loaded strictly. Its cached original
inference source hashes are recorded; the source commit was not resolved.

These are fixed sampled comparisons. Vimeo and Vimeo7 use different selections;
Vimeo7 and ATD are community mirrors whose equivalence to the official test
splits is unverified. Exact sample IDs, source revisions and the 4.26 model
checksum are in [manifest426.json](../benchmarks/manifest426.json).

Sources: [Vimeo](https://huggingface.co/datasets/paschalc24/vimeo-90k-test-full/tree/7af0ffe8b63dabcadb4dee8cf8c543e269dffb5b),
[Vimeo7](https://huggingface.co/datasets/spzhu/Ranked-Vimeo-90K/tree/41cdd4ecb7552f2f03f3b040e42bc2a85595b2a3),
[ATD](https://huggingface.co/datasets/ProgramYourFace/ATD-12k/tree/bc613323fa3721a36ffec39886a04eb6fff6b6f2),
and the [author's 4.26 archive](https://huggingface.co/hzwer/RIFE/tree/01fdc7e97404120c243c3ea7b427046e5dc7643e).

## Reproduce 4.26

Requires Python 3.10 or 3.11 with `venv` and a compute machine with at least
8 GB RAM. From the repository root:

```bash
bash tools/benchmark_426.sh
```

The command installs pinned CPU dependencies, checks the model checksum,
prepares the inputs and evaluates all 192 cases. Downloads and completed cases
are cached; rerun the same command to resume. Results are written to
`.benchmark426/results/summary.json`.

Set `BENCHMARK_WORKDIR=/path/to/storage` to put the environment, inputs and
results elsewhere. Use `--domain vimeo` for a smaller run, or
`--hf-endpoint https://hf-mirror.com` to access the same pinned sources through
a mirror. Existing inputs and models can be supplied with `--inputs` and
`--model-dir`; `BENCHMARK_SKIP_INSTALL=1 BENCHMARK_PYTHON=/path/to/python`
uses an existing environment.

## Evidence

The four-thread reproduction matched all three reference LPIPS means exactly.
A fresh install also completed all 192 cases: all 576 input RGB images matched,
and the largest domain LPIPS difference was `6.4e-8`. Fresh-install validation
used one thread, so its timings are separate from the table.
See [reproduction validation](../benchmarks/reproduction-validation.json).

[Domain results and provenance](../benchmarks/results/model-performance-results.json) ·
[Per-case measurements](../benchmarks/results/model-performance-cases.jsonl) ·
[Machine-readable protocol](../benchmarks/results/model-performance-protocol.json).
