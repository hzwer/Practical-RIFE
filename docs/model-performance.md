# Sampled model performance

Use the same64 cases per domain for each neural model. Report LPIPS plus
inference latency; do not count scales or repetitions as new cases. The first
models are4.26 standard,4.25 standard and4.25 lite. The README's existing4.25
recommendation is retained until the comparison is populated.

| Model | Domain | Scale | Cases | Mean LPIPS ↓ | Latency median / P95 |
|---|---|---:|---:|---:|---:|
| 4.26 standard | ATD community, native960×540 | 1 | 64 | 0.041108 | 736.6 /931.3ms |
| 4.26 standard | Native1920×1080 | 1 | 64 planned | Pending | Pending |
| 4.26 standard | Native3840×2160 | 1 /0.5 separately | 64 planned | Pending | Pending |
| 4.25 standard /lite | Same domain inputs | Same settings | 64 each planned | Pending | Pending |

[Per-case LPIPS and latency](model-performance-results.json) /
[Simple comparison settings](model-performance-protocol.json).

Inputs are RGB source triplets with t=.5 ground truth used only for LPIPS.
The predictor uses native images, the current script's zero-padding alignment,
FP32, noTTA and originalA/B endpoints. Outputs use common nearest-round/clamp
RGBuint8; LPIPS AlexNetv0.1 runs on nativeRGB[-1,1], without metric resize.
The demo's byte truncation is a different quantization convention.

Latency is CPU model-forward walltime on4 threads, excluding model load,
decode, input preparation, LPIPS and PNG writing. Discard two warmup calls,
then measure one inference per case; median/P95 summarize the64-case
distribution. GPU measurements, if added, stay separate and use synchronized
timing. Device, precision, resolution andscale accompany every row.

ATD uses64 distinct triplets from the existing community mirror, with native
960×540 images. This is not verified as an officialATD test score.
1080p/4K currently use BBB Sunflower. The input preparations are separate
native encoded sources;4K is not an upscale of1080p. The64 planned BBB triplets
are from a short window of onefilm, so these are simple model comparisons,
not a broad multi-video leaderboard.

Sources:
- [ATD mirror, fixed revision](https://huggingface.co/datasets/ProgramYourFace/ATD-12k/tree/bc613323fa3721a36ffec39886a04eb6fff6b6f2).
- [BBB Sunflower downloads](https://bbb3d.renderfarming.net/download.html), CC-BY3.0:
  Blender Foundation2008 /Janus B.Kristensen2013 Sunflower changes.
- [Author's4.26 archive, fixed revision](https://huggingface.co/hzwer/RIFE/tree/01fdc7e97404120c243c3ea7b427046e5dc7643e).

Earlier two1080/sixATD pilot results are excluded from the performance table
because they are below the requested64-case count. Other models and domains
are filled as their batches complete; pending cells are not zero scores.
