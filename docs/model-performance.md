# Sampled model performance

The README uses one row per model with:
**Vimeo 64 LPIPS / Vimeo7 64 LPIPS / ATD 64 LPIPS / mean LPIPS / mean latency**.

All model rows use scale 1, FP32, CPU, 4 threads initially. Each domain reuses
the same 64 fixed inputs across models. The mean LPIPS is
`(Vimeo_mean + Vimeo7_mean + ATD_mean)/3`. Mean latency is the mean of all 192
warmed model inference times; with 64 cases per domain this also equals the mean
of the three domain latency means. Overall fields remain pending until all
three groups are complete. Sixteen model rows are complete;3.8 and3.1 remain
pending because their linked Google Drive archives timed out and the Baidu
public-share password/file-list access succeeded but anonymous downloads did
not return either ZIP (direct-link HTTP403 and browser download/verification
failures). Both archive inputs are still required. Their original download links are retained.

Latency excludes weight loading, input decode/preparation, LPIPS and PNG writing.
Discard two warmup calls, then measure one forward per case. Only means are
displayed. CPU / GPU results stay separate. A batch on one worker compares
4.26 and 4.25 on the same Vimeo/ATD inputs to reduce CPU-worker variation.

[Domain summaries](model-performance-results.json) /
[Individual measurements](model-performance-cases.jsonl) /
[Settings](model-performance-protocol.json).

## Completed domain measurements

Vimeo and ATD measurements below are from the completed shared-worker batch.
Vimeo7 uses frames 1 and 7 to predict frame 4; per-domain hardware is recorded in
the linked results metadata.

| Model | Domain | Cases | Mean LPIPS ↓ | Mean CPU latency (ms) |
|---|---|---:|---:|---:|
| 4.26 standard | Vimeo 448×256 | 64 | 0.016732 | 274.1 |
| 4.26 standard | Vimeo7 im1/im7→im4 | 64 | 0.004216 | 260.1 |
| 4.26 standard | ATD community 960×540 | 64 | 0.041108 | 1289.0 |
| 4.25 standard | Vimeo 448×256 | 64 | 0.016817 | 274.2 |
| 4.25 standard | Vimeo7 im1/im7→im4 | 64 | 0.004140 | 252.0 |
| 4.25 standard | ATD community 960×540 | 64 | 0.041482 | 1262.9 |
| 4.25 lite | Vimeo 448×256 | 64 | 0.020057 | 246.7 |
| 4.25 lite | Vimeo7 im1/im7→im4 | 64 | 0.004510 | 245.7 |
| 4.25 lite | ATD community 960×540 | 64 | 0.045074 | 1134.7 |
| 4.22 standard | Vimeo 448×256 | 64 | 0.016182 | 318.3 |
| 4.22 standard | Vimeo7 im1/im7→im4 | 64 | 0.003604 | 322.5 |
| 4.22 standard | ATD community 960×540 | 64 | 0.041444 | 1502.2 |
| 4.22 lite | Vimeo 448×256 | 64 | 0.017609 | 230.7 |
| 4.22 lite | Vimeo7 im1/im7→im4 | 64 | 0.003419 | 224.3 |
| 4.22 lite | ATD community 960×540 | 64 | 0.040134 | 1072.2 |
| 4.21 standard | Vimeo 448×256 | 64 | 0.015274 | 338.2 |
| 4.21 standard | Vimeo7 im1/im7→im4 | 64 | 0.003420 | 331.0 |
| 4.21 standard | ATD community 960×540 | 64 | 0.038567 | 1539.1 |
| 4.20 standard | Vimeo 448×256 | 64 | 0.015637 | 307.6 |
| 4.20 standard | Vimeo7 im1/im7→im4 | 64 | 0.003493 | 296.0 |
| 4.20 standard | ATD community 960×540 | 64 | 0.038926 | 1248.0 |
| 4.18 standard | Vimeo 448×256 | 64 | 0.015085 | 302.4 |
| 4.18 standard | Vimeo7 im1/im7→im4 | 64 | 0.003274 | 297.6 |
| 4.18 standard | ATD community 960×540 | 64 | 0.038669 | 1223.2 |
| 4.17 standard | Vimeo 448×256 | 64 | 0.015285 | 278.7 |
| 4.17 standard | Vimeo7 im1/im7→im4 | 64 | 0.003252 | 273.5 |
| 4.17 standard | ATD community 960×540 | 64 | 0.039677 | 1228.8 |
| 4.17 lite | Vimeo 448×256 | 64 | 0.019036 | 214.4 |
| 4.17 lite | Vimeo7 im1/im7→im4 | 64 | 0.003955 | 201.7 |
| 4.17 lite | ATD community 960×540 | 64 | 0.044394 | 866.0 |
| 4.15 standard | Vimeo 448×256 | 64 | 0.015897 | 308.0 |
| 4.15 standard | Vimeo7 im1/im7→im4 | 64 | 0.003630 | 279.2 |
| 4.15 standard | ATD community 960×540 | 64 | 0.041479 | 1280.3 |
| 4.15 lite | Vimeo 448×256 | 64 | 0.016940 | 208.1 |
| 4.15 lite | Vimeo7 im1/im7→im4 | 64 | 0.003637 | 210.9 |
| 4.15 lite | ATD community 960×540 | 64 | 0.042886 | 892.8 |
| 4.14 standard | Vimeo 448×256 | 64 | 0.016402 | 292.6 |
| 4.14 standard | Vimeo7 im1/im7→im4 | 64 | 0.003552 | 303.7 |
| 4.14 standard | ATD community 960×540 | 64 | 0.041972 | 1711.5 |
| 4.14 lite | Vimeo 448×256 | 64 | 0.018500 | 260.0 |
| 4.14 lite | Vimeo7 im1/im7→im4 | 64 | 0.003707 | 261.5 |
| 4.14 lite | ATD community 960×540 | 64 | 0.044785 | 1197.2 |
| 4.9.2 standard | Vimeo 448×256 | 64 | 0.018970 | 229.5 |
| 4.9.2 standard | Vimeo7 im1/im7→im4 | 64 | 0.003636 | 241.4 |
| 4.9.2 standard | ATD community 960×540 | 64 | 0.045823 | 1045.8 |
| 4.3 standard | Vimeo 448×256 | 64 | 0.028803 | 179.8 |
| 4.3 standard | Vimeo7 im1/im7→im4 | 64 | 0.003788 | 158.3 |
| 4.3 standard | ATD community 960×540 | 64 | 0.046260 | 650.8 |

Per-domain latency depends on the CPU worker. These timings replace the
initial measurements from separate workers. Overall three-domain means
remain pending until all three groups have 64 measurements.


## Supplementary 1080p results

| Model | Scale | Cases | Mean LPIPS ↓ | Mean CPU latency (ms) |
|---|---:|---:|---:|---:|
| 4.26 standard | 1 | 64 | 0.008623 | 3644.4 |

1080p is retained here and excluded from the requested Vimeo/Vimeo7/ATD averages.

## Inputs and predictor

Vimeo uses 64 existing validation triplets, native 448×256, im1/im3→im2.
ATD uses 64 existing community-mirror triplets, native 960×540; equivalence to the
official test set is unverified. Vimeo7 uses actual seven-frame sequences from a pinned community archive,
with im1/im7→im4 at native 448×256. The first64 complete sequences in
`00001.tar` form the fixed subset. Vimeo triplets and Vimeo7 use different fixed
selections. Equivalence to the official split is unverified.
These are simple model comparisons, not 64 independent-video benchmarks.

The predictor uses original A/B endpoints, t=0.5, no TTA and current script
zero padding. Outputs use nearest-round/clamp RGB uint8. LPIPS AlexNet v0.1 uses
RGB [-1, 1] at the evaluation resolution without further resize; GT enters only the metric.
The demo's byte truncation is a different convention.

Sources:

- [Vimeo7 community archive, fixed revision](https://huggingface.co/datasets/spzhu/Ranked-Vimeo-90K/tree/41cdd4ecb7552f2f03f3b040e42bc2a85595b2a3);64 actual septuplets, im1/im7→im4.
- [ATD mirror, fixed revision](https://huggingface.co/datasets/ProgramYourFace/ATD-12k/tree/bc613323fa3721a36ffec39886a04eb6fff6b6f2).
- [Author's 4.26 archive](https://huggingface.co/hzwer/RIFE/tree/01fdc7e97404120c243c3ea7b427046e5dc7643e).
- [4.25 public weight mirror](https://huggingface.co/Upsampler/rife-4-25/tree/f0fcc3b4c1d3a536baef3b496a235b7128a497c6);
  its card states the official weights are mirrored unchanged.
- [4.9.2 public archive mirror](https://huggingface.co/Bash2X/RIFE-Models/tree/feaf6d11238b4a1e9f015a5d18c18df152affd20);the archive's own wrapper and inference weights are used.
- [Community PyTorch network sources](https://github.com/HolyWu/vs-rife/tree/3488617283db7c428a83ba4a19382285da698b6a/vsrife);the 4.25 standard checkpoint is byte-identical to the existing mirror and a three-case control matches FP32 outputs exactly. Other versions require matching inference weights. For4.3,the pinned community
inference graph contains block0..block3 and warping;archived `block_tea`,
`contextnet` and `unet` modules are absent from that graph. The loader verifies
that they are not referenced,keeps all inference parameters matched,and records
the unused checkpoint keys in runtime metadata.


## Reproduce426

From a fresh checkout:

```bash
bash tools/benchmark_426.sh
```

The command creates `.benchmark426/venv`, installs pinned CPU PyTorch/metric
dependencies, downloads the author's fixed 4.26 archive and prepares the same
64 Vimeo, 64 ATD community and 64 Vimeo7 inputs. Source revisions and sample
IDs are in [manifest426.json](../benchmarks/manifest426.json).
Model SHA-256 is checked. Data/model downloads and completed case results are
cached so the same command can continue after an interruption.

Default settings match the table: scale 1, FP32, CPU with four threads, t=0.5 and two warmup
calls. `summary.json` contains the three LPIPS scores, their arithmetic mean and
mean model forward latency. Hardware changes latency; CPU/GPU/library changes
can also produce small numerical differences. The existing-environment one-command run completed192 cases and reproduced
all three4.26 LPIPS domain means exactly. Fresh installation, automatic model/input preparation and all192 cases also
passed. All576 RGB input images match the fixed reference pixels exactly;
the largest domain LPIPS difference is6.4e-8 (same six decimals).
Fresh validation used one CPU thread; its timings are separate from the
four-thread table. [Validation record](../benchmarks/reproduction-validation.json).

Requirements: Python 3.10 or 3.11 with venv and a compute machine with 8 GB RAM for
the full Vimeo/Vimeo7/ATD run. First setup includes dependency and input downloads; subsequent runs reuse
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
sources. `--device cuda` is explicit and
requires a CUDA-capable PyTorch environment; it does not reproduce CPU latency.
No RIFE/FFmpeg runtime defaults are changed by this benchmark entry point.
