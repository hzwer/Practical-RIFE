# Sampled model performance

The README uses one row per model with:
**Vimeo 64 LPIPS / 2K 64 LPIPS / ATD 64 LPIPS / mean LPIPS / mean latency**.

All model rows use scale 1, FP32, CPU, 4 threads initially. Each domain reuses
the same 64 fixed inputs across models. The mean LPIPS is
`(Vimeo_mean + 2K_mean + ATD_mean)/3`. Mean latency is the mean of all 192
warmed model inference times; with 64 cases per domain this also equals the mean
of the three domain latency means. Overall fields remain pending until all
three groups are complete.

Latency excludes weight loading, input decode/preparation, LPIPS and PNG writing.
Discard two warmup calls, then measure one forward per case. Only means are
displayed. CPU / GPU results stay separate. A batch on one worker compares
4.26 and 4.25 on the same Vimeo/ATD inputs to reduce CPU-worker variation.

[Domain summaries](model-performance-results.json) /
[Individual measurements](model-performance-cases.jsonl) /
[Settings](model-performance-protocol.json).

## Completed domain measurements

Vimeo and ATD measurements below are from the completed shared-worker batch.
2K measurements use a later CPU worker; per-domain hardware is recorded in the
linked results metadata.

| Model | Domain | Cases | Mean LPIPS ↓ | Mean CPU latency (ms) |
|---|---|---:|---:|---:|
| 4.26 standard | Vimeo 448×256 | 64 | 0.016732 | 247.7 |
| 4.26 standard | 2K 2560×1440 | 64 | 0.007146 | 7923.8 |
| 4.26 standard | ATD community 960×540 | 64 | 0.041108 | 1193.8 |
| 4.25 standard | Vimeo 448×256 | 64 | 0.016817 | 249.5 |
| 4.25 standard | ATD community 960×540 | 64 | 0.041482 | 1214.2 |

Per-domain latency depends on the CPU worker. These timings replace the
initial measurements from separate workers. Overall three-domain means
remain pending until all three groups have 64 measurements.


## Supplementary 1080p results

| Model | Scale | Cases | Mean LPIPS ↓ | Mean CPU latency (ms) |
|---|---:|---:|---:|---:|
| 4.26 standard | 1 | 64 | 0.008623 | 3644.4 |

1080p is retained here and excluded from the requested Vimeo/2K/ATD averages.

## Inputs and predictor

Vimeo uses 64 existing validation triplets, native 448×256, im1/im3→im2.
ATD uses 64 existing community-mirror triplets, native 960×540; equivalence to the
official test set is unverified. BBB 2K inputs use OpenCV INTER_AREA to resize native 3840×2160 frames to
2560×1440. All 64 triplets come from a short window of one film.
These are simple model comparisons, not 64 independent-video benchmarks.

The predictor uses original A/B endpoints, t=0.5, no TTA and current script
zero padding. Outputs use nearest-round/clamp RGB uint8. LPIPS AlexNet v0.1 uses
RGB [-1, 1] at the evaluation resolution without further resize; GT enters only the metric.
The demo's byte truncation is a different convention.

Sources:

- [ATD mirror, fixed revision](https://huggingface.co/datasets/ProgramYourFace/ATD-12k/tree/bc613323fa3721a36ffec39886a04eb6fff6b6f2).
- [BBB Sunflower downloads](https://bbb3d.renderfarming.net/download.html), CC-BY 3.0:
  Blender Foundation 2008 / Janus B.Kristensen 2013 Sunflower changes.
- [Author's 4.26 archive](https://huggingface.co/hzwer/RIFE/tree/01fdc7e97404120c243c3ea7b427046e5dc7643e).
- [4.25 public weight mirror](https://huggingface.co/Upsampler/rife-4-25/tree/f0fcc3b4c1d3a536baef3b496a235b7128a497c6);
  its card states the official weights are mirrored unchanged.


## Reproduce426

From a fresh checkout:

```bash
bash tools/benchmark_426.sh
```

The command creates `.benchmark426/venv`, installs pinned CPU PyTorch/metric
dependencies, downloads the author's fixed 4.26 archive and prepares the same
64 Vimeo, 64 ATD community and 64 2K inputs. Source revisions and sample
IDs are in [manifest426.json](../benchmarks/manifest426.json).
Model SHA-256 is checked. Data/model downloads and completed case results are
cached so the same command can continue after an interruption.

Default settings match the table: scale 1, FP32, CPU with four threads, t=0.5 and two warmup
calls. `summary.json` contains the three LPIPS scores, their arithmetic mean and
mean model forward latency. Hardware changes latency; CPU/GPU/library changes
can also produce small numerical differences. The 4.26 reference row is complete; the fresh reproduction workflow is still
being verified.

Requirements: Python 3.10 or 3.11 with venv and a compute machine with 16 GB RAM for
the full 2K run. FFmpeg is supplied by the pinned `imageio-ffmpeg` package.
First setup includes dependency and input downloads; subsequent runs reuse
them. The initial benchmark may take tens of minutes or longer on CPU.

Run a smaller domain first:

```bash
bash tools/benchmark_426.sh --domain vimeo
```

Use an existing environment/data/model without reinstalling:

```bash
BENCHMARK_SKIP_INSTALL=1 BENCHMARK_PYTHON=python3 bash tools/benchmark_426.sh \
  --inputs /path/to/data --model-dir /path/to/RIFEv4.26_0921 --output /path/to/results
```

The manifest describes the expected input paths. `--hf-endpoint` or
`HF_ENDPOINT` can select `https://hf-mirror.com` for the same pinned HuggingFace
sources. `--ffmpeg` overrides the executable. `--device cuda` is explicit and
requires a CUDA-capable PyTorch environment; it does not reproduce CPU latency.
No RIFE/FFmpeg runtime defaults are changed by this benchmark entry point.
