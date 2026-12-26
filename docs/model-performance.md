# Sampled model performance

The README uses one row per model with:
**Vimeo 64 LPIPS /4K 64 LPIPS /ATD 64 LPIPS /mean LPIPS /mean latency**.

All model rows use scale 1, FP32, CPU, 4 threads initially. Each domain reuses
the same64 fixed inputs across models. The mean LPIPS is
`(Vimeo_mean +4K_mean +ATD_mean)/3`. Mean latency is the mean of all 192
warmed model inference times; with64 cases per domain this also equals the mean
of the three domain latency means. Overall fields remain pending until all
three groups are complete.

Latency excludes weight loading,input decode/preparation,LPIPS and PNG writing.
Discard two warmup calls,then measure one forward per case. Only means are
displayed. CPU / GPU results stay separate. A batch on one worker compares
4.26 and 4.25 on the same Vimeo/ATD inputs to reduce CPU-worker variation.

[Domain summaries](model-performance-results.json) /
[Individual measurements](model-performance-cases.jsonl) /
[Settings](model-performance-protocol.json).

## Completed domain measurements

These domain rows will be refreshed from the current shared-worker batch.

| Model | Domain | Cases | Mean LPIPS ↓ | Mean CPU latency (ms) |
|---|---|---:|---:|---:|
| 4.26 standard | Vimeo 448×256 | 64 | 0.016732 | 247.7 |
| 4.26 standard | ATD community 960×540 | 64 | 0.041108 | 772.3 |
| 4.25 standard | Vimeo 448×256 | 64 | 0.016817 | 249.5 |
| 4.25 standard | ATD community 960×540 | 64 | 0.041482 | 1274.9 |

Per-domain latency depends on the CPU worker. The shared-worker Vimeo/ATD
batch replaces initial timings as groups complete. Overall three-domain means
remain pending until all three groups have 64 measurements.


## Supplementary1080p results

| Model | Scale | Cases | Mean LPIPS ↓ | Mean CPU latency (ms) |
|---|---:|---:|---:|---:|
| 4.26 standard | 1 | 64 | 0.008623 | 3644.4 |

1080p is retained here and excluded from the requested Vimeo/4K/ATD averages.

## Inputs and predictor

Vimeo uses64 existing validation triplets, native 448×256, im1/im3→im2.
ATD uses64 existing community-mirror triplets, native 960×540; equivalence to the
official test set is unverified. BBB1080p/4K use separate native encoded sources,
with64 triplets from a short window of one film.4K is not upscaled 1080p.
These are simple model comparisons, not64independent-video benchmarks.

The predictor uses original A/B endpoints, t=0.5, no TTA and current script
zero padding. Outputs use nearest-round/clamp RGB uint8. LPIPS AlexNet v0.1 uses
native RGB [-1, 1] without resize;GT enters only the metric.
The demo's byte truncation is a different convention.

Sources:
- [ATD mirror, fixed revision](https://huggingface.co/datasets/ProgramYourFace/ATD-12k/tree/bc613323fa3721a36ffec39886a04eb6fff6b6f2).
- [BBB Sunflower downloads](https://bbb3d.renderfarming.net/download.html), CC-BY3.0:
  Blender Foundation 2008 /Janus B.Kristensen 2013 Sunflower changes.
- [Author's 4.26 archive](https://huggingface.co/hzwer/RIFE/tree/01fdc7e97404120c243c3ea7b427046e5dc7643e).
- [4.25 public weight mirror](https://huggingface.co/Upsampler/rife-4-25/tree/f0fcc3b4c1d3a536baef3b496a235b7128a497c6);
  its card states the official weights are mirrored unchanged.
