"""Release check for xai_nulls: does the package do what its README shows, outside this repo?

tests/test_xai_nulls.py imports the package from the repository root, so it cannot notice a broken
pyproject.toml, a missing module in the wheel, or a README example that no longer runs. This script
runs after `pip install` into a clean venv (src/slurm/package_check.sbatch) from a directory
outside the repository, on synthetic data:

  part "core"    (clean venv, numpy only): the README usage, step by step.
  part "quantus" (project venv, Quantus 0.5.3 + torch): `as_quantus_explain_func` inside real
                 Quantus metrics, which the test suite never does.

Usage: python package_smoke.py core|quantus  (via the sbatch file, not on the login node).
"""
import sys
from pathlib import Path

import numpy as np

import xai_nulls
from xai_nulls import admissibility, correction, nulls

REPO = Path(__file__).resolve().parents[1]
B, SIZE = 64, 224


def synthetic(seed=0):
    """Normalised images, centred boxes of random size as masks, and maps that peak in the box."""
    rng = np.random.default_rng(seed)
    images = rng.normal(size=(B, 3, SIZE, SIZE)).astype(np.float32)
    masks = np.zeros((B, SIZE, SIZE), dtype=bool)
    for i, h in enumerate(rng.integers(20, 90, size=B)):
        cy, cx = rng.integers(h, SIZE - h, size=2)
        masks[i, cy - h:cy + h, cx - h:cx + h] = True
    attrs = (masks + 0.3 * rng.random((B, SIZE, SIZE))).astype(np.float32)
    return images, masks, attrs


def core():
    where = Path(xai_nulls.__file__).resolve()
    print("xai_nulls imported from", where)
    assert REPO not in where.parents, "imported from the repository, not from the installed package"

    images, masks, attrs = synthetic()
    heldout = synthetic(seed=1)[2]

    # 1. The family, as in the README.
    family = nulls.family(size=SIZE, heldout_attributions=heldout)
    assert len(family) == 8, sorted(family)
    for name, fn in family.items():
        m = fn(images)
        assert m.shape == (B, SIZE, SIZE) and m.dtype == np.float32, (name, m.shape, m.dtype)
    assert np.array_equal(family["random_uniform"](images), family["random_uniform"](images)), \
        "noise must be reproducible per input"
    noise = family["random_uniform"]
    assert np.array_equal(noise(images[5:6]), noise(images)[5:6]), \
        "noise must be seeded per image, not per batch"

    # 2. Admissibility: a real map that is ahead must pass, one that is not must not.
    rng = np.random.default_rng(2)
    good = {"m": rng.normal(1.0, 0.5, B)}
    nul = {"blob": rng.normal(0.0, 0.5, B), "const": rng.normal(-0.5, 0.5, B)}
    res = admissibility.admissible(good, nul, higher_is_better=True)
    assert res["admissible"] and res["best_null"] == "blob" and not res["null_wins"], res
    res = admissibility.admissible(nul, good, higher_is_better=True)
    assert not res["admissible"] and res["null_wins"], res
    print("admissible:", {k: res[k] for k in ("margin", "ci_lo", "ci_hi", "best_null")})

    # 3. The correction and its gate, as in the README.
    d = correction.delta(attrs, masks)
    assert d["localises"] and d["delta"] > 0, d
    null_deltas = {k: correction.delta(fn(images), masks) for k, fn in family.items()}
    passed, failures = correction.gate(null_deltas)
    assert passed, failures
    print("delta real %.4f; max |delta| over nulls %.5f"
          % (d["delta"], max(abs(r["delta"]) for r in null_deltas.values())))

    # 3b. The general correction (Eq. 1) with a plain numpy metric: on off-mask mass it must be
    #     the closed form above, and a blob must score zero mean.
    g = correction.corrected_scores(correction.off_mask_mass, attrs[:16], masks[:16],
                                    higher_is_better=False, screen_nan=False)
    assert abs(g["delta"] - correction.delta(attrs[:16], masks[:16])["delta"]) < 1e-12, g["delta"]
    assert g["corrected"].shape == (16,) and g["matrix"].shape == (16, 16)
    blob = correction.corrected_scores(correction.off_mask_mass,
                                       family["centred_gaussian@s56"](images[:16]), masks[:16])
    assert abs(blob["delta"]) < 1e-12, blob["delta"]

    # 4. Image-only maps, as in the README.
    imf = nulls.image_family()
    assert sorted(imf) == ["excess_green", "excess_green@bl7", "sobel", "sobel@bl7"], sorted(imf)
    for name, fn in imf.items():
        img = correction.delta(fn(images), masks)
        assert np.isfinite(img["delta"]), (name, img)
    print("core: OK")


def quantus_part():
    import quantus
    import torch

    print("quantus", quantus.__version__, "| xai_nulls from", Path(xai_nulls.__file__).resolve())
    assert REPO not in Path(xai_nulls.__file__).resolve().parents
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 7, stride=4), torch.nn.ReLU(),
                                torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                torch.nn.Linear(4, 3)).eval()
    images, masks, _ = synthetic()
    x, s = images[:8], masks[:8, None].astype(np.float32)
    y = model(torch.from_numpy(x)).argmax(1).numpy()

    family = nulls.family(size=SIZE)
    for name in ("centred_gaussian@s20", "random_uniform"):
        fn = nulls.as_quantus_explain_func(family[name])
        common = dict(model=model, x_batch=x, y_batch=y, a_batch=None, explain_func=fn,
                      device="cpu")
        sp = quantus.Sparseness(disable_warnings=True)(**common)
        pg = quantus.PointingGame(disable_warnings=True)(**common, s_batch=s)
        mpr = quantus.RandomLogit(num_classes=3, disable_warnings=True)(**common)
        for metric, out in (("Sparseness", sp), ("PointingGame", pg), ("RandomLogit", mpr)):
            out = np.asarray(out, dtype=float)
            assert out.shape == (8,) and np.isfinite(out).all(), (name, metric, out)
        print(f"{name}: Sparseness {np.mean(sp):.3f}, PointingGame {np.mean(pg):.2f}, "
              f"RandomLogit {np.mean(mpr):.3f}")

    # The corrected score on real Quantus localisation metrics, as the README shows it: a blob
    # must score zero mean, a map that peaks in its own mask must score above zero, and the
    # instance path must give the matrix the public Metric.__call__ gives.
    _, _, attrs = synthetic()
    n = 12
    blob = family["centred_gaussian@s56"](images[:n])
    results = {}
    for metric in (quantus.PointingGame(disable_warnings=True),
                   quantus.RelevanceRankAccuracy(disable_warnings=True),
                   quantus.AttributionLocalisation(disable_warnings=True)):
        mname = type(metric).__name__
        real = correction.quantus_corrected_scores(metric, attrs[:n], masks[:n], images[:n])
        null = correction.quantus_corrected_scores(metric, blob, masks[:n], images[:n])
        assert real["delta"] > 0 and real["localises"], (mname, real["delta"])
        assert abs(null["delta"]) < 1e-12, (mname, null["delta"])
        results[mname] = null
        print(f"{mname}: corrected real {real['delta']:+.4f}, blob {null['delta']:+.1e}")
    call = correction.quantus_corrected_scores(quantus.PointingGame(disable_warnings=True),
                                               attrs[:n], masks[:n], images[:n], via="call")
    inst = correction.quantus_corrected_scores(quantus.PointingGame(disable_warnings=True),
                                               attrs[:n], masks[:n], images[:n])
    assert np.array_equal(call["matrix"], inst["matrix"]), "instance path drifted from __call__"
    passed, failures = correction.gate(results)
    assert passed, failures
    print("quantus: OK")


if __name__ == "__main__":
    {"core": core, "quantus": quantus_part}[sys.argv[1]]()
