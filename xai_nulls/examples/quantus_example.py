"""xai_nulls with Quantus, end to end: the null maps, the test and the correction.

Runs in under a minute on a CPU with a toy model and synthetic images. To use it on your own
data, replace the block marked YOUR DATA (model, images, labels, annotations, and the saliency
maps of your XAI methods); everything below it stays as it is.

Needs quantus==0.5.3 and torch next to the package:
    pip install ./xai_nulls quantus==0.5.3 torch
    python xai_nulls/examples/quantus_example.py
"""
import numpy as np
import quantus
import torch

from xai_nulls import admissibility, correction, nulls

SIZE, N = 224, 32

# ---- YOUR DATA ---------------------------------------------------------------------------------
rng = np.random.default_rng(0)
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 7, stride=4), torch.nn.ReLU(),
                            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                            torch.nn.Linear(4, 3)).eval()
x = rng.normal(size=(N, 3, SIZE, SIZE)).astype(np.float32)        # normalised network input
y = model(torch.from_numpy(x)).argmax(1).numpy()                  # the class to explain
masks = np.zeros((N, SIZE, SIZE), dtype=bool)                     # one annotation per image
for i, h in enumerate(rng.integers(20, 90, size=N)):
    cy, cx = rng.integers(h, SIZE - h, size=2)
    masks[i, cy - h:cy + h, cx - h:cx + h] = True
# Stand-ins for two XAI methods: maps that peak in the annotation, one sharper than the other.
real_maps = {"method_a": (masks + 0.3 * rng.random((N, SIZE, SIZE))).astype(np.float32),
             "method_b": (masks + 1.0 * rng.random((N, SIZE, SIZE))).astype(np.float32)}
# Saliency maps of the same method on images the metric will not score, for the dataset-mean null.
heldout_maps = real_maps["method_a"][::-1].copy()
# ------------------------------------------------------------------------------------------------

# 1. The eight null maps: constant, uniform noise, centred Gaussian blobs at five widths, and the
#    mean saliency map over held-out images. None of them depends on the image or the model.
family = nulls.family(size=SIZE, heldout_attributions=heldout_maps)
null_maps = {name: fn(x) for name, fn in family.items()}


def scores(metric, maps, **kw):
    """Per-image scores of one Quantus metric for a batch of precomputed maps."""
    out = metric(model=model, x_batch=x, y_batch=y, a_batch=maps[:, None], device="cpu", **kw)
    return np.asarray(out, dtype=float)


def per_map(metric, **kw):
    """Score every real and every null map. Quantus refuses some maps, a constant one among them;
    report that instead of dropping the map silently."""
    real = {k: scores(metric, a, **kw) for k, a in real_maps.items()}
    null = {}
    for k, a in null_maps.items():
        try:
            null[k] = scores(metric, a, **kw)
        except Exception as e:  # noqa: BLE001 - Quantus raises plain asserts and ValueErrors
            print(f"   {type(metric).__name__} refuses {k}: {type(e).__name__}")
    return real, null


# 2. The test: does the best real map beat the best null map at a 95% bootstrap interval?
for metric, higher, kw in (
        (quantus.AttributionLocalisation(disable_warnings=True), True, {"s_batch": masks[:, None]}),
        (quantus.Sparseness(disable_warnings=True), True, {})):
    real, null = per_map(metric, **kw)
    r = admissibility.admissible(real, null, higher_is_better=higher)
    verdict = "passes" if r["admissible"] else "does not pass"
    print(f"{type(metric).__name__} {verdict}: best real {r['best_real']} vs best null "
          f"{r['best_null']}, margin {r['margin']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]")

# A metric that re-explains the input (Random Logit, Max-Sensitivity, MPRT) needs an explain
# function rather than stored maps. A null map becomes one:
explain = nulls.as_quantus_explain_func(family["centred_gaussian@s20"])
rl = quantus.RandomLogit(num_classes=3, disable_warnings=True)(
    model=model, x_batch=x, y_batch=y, a_batch=None, explain_func=explain, device="cpu")
print(f"RandomLogit on the sigma-20 blob: {np.mean(rl):.3f}")

# 3. The correction for localisation metrics: each map is also scored against every other image's
#    annotation, and that permuted score is subtracted. An image-independent map scores zero by
#    construction, so a corrected score above zero says the map is about its own image.
metric = quantus.AttributionLocalisation(disable_warnings=True)
for name, maps in real_maps.items():
    c = correction.quantus_corrected_scores(metric, maps, masks, x)
    print(f"corrected {name}: {c['delta']:+.4f} [{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}]")
# The acceptance test of the correction: every null map must correct to zero.
passed, failures = correction.gate({k: correction.quantus_corrected_scores(metric, a, masks, x)
                                    for k, a in null_maps.items()})
print("every null map corrects to zero:", passed, failures or "")

# 4. Maps computed from the image without the model: an edge map and a map of green pixels. The
#    correction cannot zero them, so a real map should beat them too. In the paper the third
#    image-only map is Grad-CAM with random weights. For your own data, run your XAI method on a
#    randomly initialised copy of your model (for example timm.create_model(arch,
#    pretrained=False)): it reads the image through the network's structure but has learnt
#    nothing. Score it like real_maps above.
best = max(real_maps, key=lambda k: correction.delta(real_maps[k], masks)["delta"])
d = correction.delta(real_maps[best], masks)
for name, fn in nulls.image_family().items():
    img = correction.delta(fn(x), masks)
    flag = "  <- as good as the best real map" if img["delta"] >= d["delta"] else ""
    print(f"image-only {name:<17} {img['delta']:+.4f} (best real {best} {d['delta']:+.4f}){flag}")
