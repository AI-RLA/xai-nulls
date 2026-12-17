# xai-nulls

Content-free baselines and a prior-corrected localisation score for XAI evaluation.

## The problem

Evaluation metrics for attribution methods are usually reported without a control. Where one
appears, it is a single uniform-random map described as the *theoretical lower bound*.

That assumption is false. A **structured** content-free map is not a floor — it is a ceiling on some
metrics. Measured on 18 Quantus metrics from all six of its categories, on ten models (five
agricultural datasets × ResNet50 and ViT-B/16; eight of the ten for localisation, since DeepWeeds
has no annotations), with the best real method required to beat the *best* of up to eight null
maps at a 95% bootstrap interval:

| Category | tests passed | a null map wins outright |
|---|---|---|
| Robustness (Max-Sensitivity) | **0 / 10** | **10** |
| Complexity (Sparseness, Complexity, Effective Complexity) | **2 / 30** ² | **27** |
| Faithfulness (Faithfulness Correlation, Pixel-Flipping, Monotonicity) | 18 / 30 | 5 |
| Localisation (six metrics, uncorrected) | 13 / 48 | 27 |
| Localisation, corrected (content-free nulls are zero by construction) | 45 / 48 | 0 ¹ |
| Localisation, corrected, with image-only nulls (`nulls.image_family`) | **16 / 48** | **23** |
| Axiomatic (Completeness, Non-Sensitivity, Input Invariance) | 18 / 30 ³ | 10 |
| Randomisation (MPRT, Random Logit) | **20 / 20** | 0 |

Source: the primary rows of `results/metric_verdicts_summary.csv` in the benchmark repository,
pinned by its `tests/test_abstract_claims.py`. Where the outcome is open at all — faithfulness and
localisation — real maps beat every null map in 31 of 78 tests.

¹ Not a result: the correction zeroes every content-free null by construction, so this row only
asks whether the best method scores above zero. The row below it asks whether it beats a map
computed from the image without the model - an edge map or a vegetation index - which the
correction cannot zero.
² One of the two Effective Complexity passes rewards all-zero ViT Grad-CAM maps and should not be
counted.
³ Completeness and Input Invariance are scored as repaired (as shipped, one returns 0.0 for every
map and the other crashes); the Non-Sensitivity passes are spurious, because the shipped code
reads a single corner pixel. Passing the null test is necessary, not sufficient.

Different nulls take first place on different metrics, and two of them sit at *opposite ends of one
parameter* — a tight blob (σ=20) maximises Sparseness, a flat blob (σ=100) maximises
Max-Sensitivity. A single mid-σ baseline masks both.

This is the same failure visual-saliency prediction diagnosed: a centre prior scores AUC 0.78 on
MIT300 against a single human observer's 0.80, yet chance, 0.51, on sAUC (Bylinskii et al. 2019,
Tab. 3) — the verdict on a map that ignores the image is set by the metric, not by the map. That
field fixed the *metric* — shuffled AUC scores an image's map against another image's fixations, so
a centre prior scores at chance by construction (Tatler et al. 2005; Zhang et al. 2008; Kümmerer et
al. 2015), and weakly-supervised localisation adopted the same centred-Gaussian null as a
no-learning baseline (Choe et al., CVPR 2020). This package applies that correction to attribution
XAI, together with a family of null maps and a null-map test for any metric.

## Usage

A runnable version with Quantus, a toy model and synthetic data is
[examples/quantus_example.py](examples/quantus_example.py). It also shows how to add a third
image-only map, your XAI method on randomly initialised weights.

```python
import numpy as np
from xai_nulls import nulls, correction, admissibility

# 1. Build the comparison set. Pass held-out real attributions to include `dataset_mean`,
#    the dataset-shaped prior — the sharpest null in the family.
family = nulls.family(size=224, heldout_attributions=heldout_attrs)

# Score each one with your existing harness (Quantus shown):
explain_func = nulls.as_quantus_explain_func(family["centred_gaussian@s20"])

# 2. Can this metric rank at all on your data?
res = admissibility.admissible(real_scores, null_scores, higher_is_better=True)
if not res["admissible"]:
    print(f"{res['best_null']} is indistinguishable from {res['best_real']} — do not rank on this")

# 3. Score localisation so a spatial prior gets zero by construction. Any Quantus localisation
#    metric (Pointing Game, Attribution Localisation, Relevance Mass / Rank Accuracy, Top-K
#    Intersection, AUC), with per-image raw, permuted and corrected scores:
import quantus
r = correction.quantus_corrected_scores(quantus.PointingGame(disable_warnings=True),
                                        attributions, masks, images)
r["raw"], r["permuted"], r["corrected"]        # per image (r["index"]: which images survived)
r["delta"], r["ci_lo"], r["localises"]         # mean corrected score, bootstrap CI over images

# Any other per-image metric: score_fn(a_batch, s_batch, x_batch) -> one score per row.
r = correction.corrected_scores(my_metric, attributions, masks, images, higher_is_better=True)

# Off-annotation mass has a closed form (one matrix product instead of n^2 metric calls):
d = correction.delta(attributions, masks)      # {'delta', 'ci_lo', 'ci_hi', 'localises', ...}

# The acceptance test. Not optional: if a null survives, the correction is wrong.
passed, failures = correction.gate({k: correction.delta(fn(images), masks)
                                    for k, fn in family.items()})
assert passed, failures

# 4. Then compare against maps that read the image but not the model. The correction cannot zero
#    these, so this is the comparison that says whether a corrected score is about the model.
for name, fn in nulls.image_family().items():          # sobel, excess_green, and @bl7 versions
    img = correction.delta(fn(images), masks)
    if img["delta"] >= d["delta"]:
        print(f"{name} localises as well as your method ({img['delta']:+.3f} vs {d['delta']:+.3f})")
```

## What the correction does

```
raw_i       = s(a_i, m_i)                  the usual score
permuted_i  = mean_{j != i} s(a_i, m_j)     the same map against everyone else's mask
corrected_i = raw_i - permuted_i            (permuted_i - raw_i if lower is better)
delta       = mean_i corrected_i            positive = genuine localisation
```

`corrected_scores` evaluates all n x n (attribution, mask) pairs - the exact permutation, not a
sample - and first drops images no pair can score (an empty mask, an all-zero map), because a NaN
breaks the identity that sends a content-free map to zero. `quantus_corrected_scores` preprocesses
the attribution batch as Quantus's `Metric.__call__` does and scores each pair with the metric's
own `evaluate_instance`, which is how the benchmark computed its corrected scores (`via="call"`
goes through the public `__call__` instead, and is slower). For n=200 that is 40,000 metric calls
per method and metric. `correction.delta` is the same correction for off-annotation mass
(lower-is-better), computed in closed form.

An explanation independent of its input draws `raw` and `permuted` from the same distribution, so
`delta` is zero *by construction, not by luck* (exactly zero, by algebra, for a map identical
across images). Verified: the eight image-independent nulls on all eight annotated models (64 null
× model cells, six Quantus localisation metrics, `results/quantus_localisation.csv`) score
|delta| ≤ 0.0015 on five of the six metrics; on the binary Pointing Game the uniform-noise map
(seeded per batch there, `nulls.random_uniform_batch`) reaches 0.042, with a bootstrap interval
that covers zero. `tests/test_abstract_claims.py` pins this.

## Caveats worth reading

- **Compare scores within a dataset, raw or corrected.** Chance depends entirely on how much of the
  frame your mask covers (0.40 for leaf silhouettes, 0.73 for lesions, 0.97 for symptoms in our
  datasets). `delta` removes chance, but chance also caps how far `delta` can go, so a larger
  `delta` on one dataset than on another does not mean better localisation.
- The uncorrected metric is fooled **when the target is large and central**, and much less when it
  is small and scattered — a blob cannot fake a 3%-of-frame scattered mask. So the correction
  matters most exactly where annotations are generous.
- `dataset_mean` must be built from images the metric will not score, or the null is fitted to its
  own test set.
- **The correction is necessary, not sufficient.** A corrected score above zero shows that a map is
  closer to its own image's annotation than to other images' annotations; any image-dependent map
  can do that. Where the annotation is the whole leaf (PlantVillage), excess green beats every
  saliency map on all six Quantus localisation metrics, raw and corrected. Only where the annotation
  marks the symptom did real methods mostly beat the image-only maps (9 of 12 tests on BRACOL, 7 of
  12 on PlantSeg). Report the image-only nulls next to any corrected localisation score.

## Pinned environment and seeds

The package depends on numpy only (`pyproject.toml`: `numpy>=1.23`, Python >= 3.10) and is
importable from the benchmark repository's root (`from xai_nulls import nulls, correction,
admissibility`). The numbers above were produced on Python 3.11 with the environment pinned in the
repository's `requirements.txt`:

| Package | Version |
|---|---|
| quantus | 0.5.3 |
| torch | 2.5.1 (CUDA 12.4 wheel) |
| timm | 1.0.11 |
| captum | 0.7.0 |
| numpy | 1.26.4 |

Quantus 0.5.3 is the version the "as shipped" verdicts refer to; `as_quantus_explain_func` was
written against its `explain_func` convention, and `correction.quantus_corrected_scores` against
its `evaluate_instance` and attribution preprocessing (the package does not import Quantus; on
another version, check the default path against `via="call"`, the public `Metric.__call__`). The
repairs of the metrics that cannot be used as shipped are in the benchmark's `src/`, not here.

Seeds, so that every number is reproducible from the released code:

- **Training, splits and attribution:** seed 42 throughout — `src/train.py --seed` (default 42),
  `src/explain.py --seed` (default 42), and the 70/15/15 split in `src/datasets.py`
  (`load_dataset(..., seed=42)`, `torch.Generator().manual_seed(seed)`). The multi-seed arm
  trains seeds 43 and 44 under their own `--tag`, so they never overwrite the seed-42 files.
- **Null maps:** `constant`, `centred_gaussian` and `dataset_mean` are deterministic.
  `random_uniform` seeds each image's map from that image's own bytes (`blake2b` of the image as
  C-contiguous float32, digest 8 bytes, into `np.random.default_rng`), so a rerun reproduces it and
  an image gets the same map whichever batch it arrives in; the maps are identical to the
  benchmark's `explain.random_uniform_image_batch` ("random_uniform@img"), the valid null for a
  metric that re-explains one image at a time (Random Logit). `nulls.random_uniform_batch`
  seeds once from the whole batch, as `explain.random_uniform_batch` does; it is kept only to
  reproduce the benchmark's stored `random_uniform` maps, which every metric except Random Logit
  scored, and should not otherwise be used: its map for an image changes with the batch.
- **Bootstrap intervals:** 5,000 paired resamples for the admissibility test
  (`admissibility.DEFAULT_N_BOOT = 5000`; the benchmark's `src/admissibility.py` uses
  `N_BOOT = 5000`, `BOOT_SEED = 20260816`) and 2,000 for the correction's interval
  (`correction.DEFAULT_N_BOOT = 2000`; `src/prior_correction.py` `N_BOOT = 2000`). Both package
  functions take `seed=0` by default.

## Provenance

Extracted from the controls in an agricultural XAI benchmark, whose code and results ship in the
same repository (`src/`, `results/`); the findings above are domain-independent.
`tests/test_xai_nulls.py` pins this package's output against the committed numbers, so the tool and
the results cannot drift apart.

MIT licensed.
