# ZSDebias Routing Evidence

[![CI](https://github.com/che-melsm/zsdebias-routing-evidence/actions/workflows/ci.yml/badge.svg)](https://github.com/che-melsm/zsdebias-routing-evidence/actions/workflows/ci.yml)

This is an upstream-free release of the local **routing evaluation** built around the official ZSDebias ViT-L/14 adaptors on CUB Waterbirds. It contains the author's NumPy verification code, derived results, figures, and seed-sensitivity summary. It does **not** redistribute upstream source code, checkpoints, raw data, or cached embeddings.

Upstream project: [Taeuk-Jang/ZSDebias](https://github.com/Taeuk-Jang/ZSDebias), inspected at `e2ae4c4`. To rerun the model forward path, obtain the upstream code, official adaptor checkpoint, and CUB ViT-L/14 features from their providers under their terms.

## Result

5,794 CUB Waterbirds test samples; canonical seed 42:

| Policy | Average accuracy | Worst-group accuracy | Gap | Debiased samples |
|---|---:|---:|---:|---:|
| Original CLIP | 84.55% | 42.99% | 41.56 pp | 0 |
| Full debiasing | 25.54% | 4.08% | 21.46 pp | 5,794 |
| `best_margin` | 83.12% | 63.86% | 19.26 pp | 972 (16.78%) |

`best_margin` keeps the original embedding unless the debiased embedding has a top-1 minus top-2 probability margin at least as large. It adds no training or inference-time labels.

![Average and worst-group accuracy](assets/figures/main_results.png)

The JSON files contain all logged policies and routing counts. `results/seed_study/seed_ranges.json` records observed sensitivity (20 seeds for margin routing: 82.57–83.41% average, 61.06–64.49% worst group). These ranges are not confidence intervals, and the canonical draw is exploratory because candidate rules were inspected on the same test split.

## Verify

Requires Python 3.10+ and NumPy only.

```bash
python -m pip install -r requirements.txt
python scripts/verify_metrics.py --tol 0.001
```

Expected: `PASS: recomputed metrics match canonical JSON and official/hybrid baselines agree.`

The script independently applies the routing rules to `results/test_signals.npz` and recomputes 11 rows. The archive contains per-sample labels, group IDs, predictions, margins/confidences, and reconstruction cosines for the public benchmark. It contains no images, embedding vectors, or model weights.

GitHub Actions runs the same verify command on Python 3.11 for every push and pull request (see [`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

## Upstream rerun

The upstream repository is linked above rather than vendored. After obtaining it and its external assets:

1. Put the CUB features under `data/CUB/` and the official checkpoint at `model/ViT-L-14_100.00_10.00_0.01_0.10_LFW+UTKFace_converge.pth` in the upstream checkout.
2. Follow the upstream environment setup. The upstream forward is stochastic; reset the RNG before each evaluation pass and fix the test loader order for a reproducible comparison.
3. Export per-sample scores for the test split. `results/test_signals.npz` is the derived evidence archive from the author's seeded evaluation; upstream files are not included here.

## Files

```text
README.md
LICENSE
NOTICE.md
requirements.txt
scripts/verify_metrics.py
results/canonical_official/metrics.json
results/canonical_hybrid/hybrid_metrics.json
results/test_signals.npz
results/recomputed_metrics.csv
results/seed_study/seed_ranges.json
assets/figures/main_results.png
assets/figures/policy_tradeoff.png
assets/figures/method_routing.png
```

No written technical report, presentation, video, or narration is included. See [NOTICE.md](NOTICE.md) for attribution and [LICENSE](LICENSE) for the rights notice.
