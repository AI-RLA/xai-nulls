"""Two shipped choices of the localisation metrics, scored both ways.

**Pointing Game ties.** Quantus counts a hit when *any* pixel tied at the map's maximum lies in the
annotation (quantus/metrics/localisation/pointing_game.py, `hit = np.any(s[max_index])`). The
constant map exploits this fully (its maximum is everywhere), but so do real saliency maps that are
piecewise constant: LIME and KernelSHAP assign one value per superpixel, so their maximum is a tie
over a whole segment, and an all-zero ViT Grad-CAM map ties everywhere like the constant map. The
tie-fair score is the share of the tied maximum that lies inside the annotation - the expected hit
rate when the tie is broken at random. It equals the shipped score whenever the maximum is unique.

**Relevance Mass Accuracy on signed maps.** RMA is the share of the map's mass inside the
annotation, but Quantus scores it with abs=False, so on signed maps (Integrated Gradients,
KernelSHAP, LIME) it leaves [0, 1] - down to -2,233 and up to 1,435 here - and "best XAI method by
mean" then picks the heaviest tail. Scored on |a|, as Attribution Localisation is by default, it
stays in [0, 1]. This is not literally the metric's definition: the Quantus docstring (and Arras et
al.) speak of the share of *positive* relevance, which max(a, 0) would give; |a| counts negative
mass too. The paper calls both 'shipped choices' (Sect. 4.2), not repairs.

Both are recomputed from the stored maps (results/explanations/<combo>/attr_*.npy) and annotations
(masks.load_eval_masks), with the null family built exactly as experiment_quantus_localisation.py
builds it (prior_correction.build_nulls), on every image with a non-empty annotation. Unlike the
published run, an image is not dropped for every arm when one arm's map is all zero (screen()); an
arm that cannot be scored on an image just has no pair there. The shipped Pointing Game is
recomputed alongside and must reproduce results/quantus_localisation.csv exactly (asserted).
Verdicts use verdict_table.gate, the published gate.

CPU only. Run via `sbatch src/slurm/verdicts.sbatch run src/localisation_repairs.py`.
Writes results/localisation_repairs_per_image.csv, results/localisation_repairs_methods.csv and
results/localisation_repairs.csv (one row per model and variant: pointing_game_shipped,
pointing_game_tiefair, relevance_mass_accuracy_abs).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
import explain as ex  # noqa: E402
import masks as mk  # noqa: E402
import prior_correction as pc  # noqa: E402
import verdict_table as vt  # noqa: E402

RES = al.ROOT / "results"
LOC_COMBOS = [c for c in al.ALL_COMBOS if c[0] != "deepweeds"]
SCORES = ["pointing_game_shipped", "pointing_game_tiefair", "relevance_mass_accuracy_abs"]


def per_image(dataset: str, arch: str, tag: str | None = None) -> pd.DataFrame:
    """Per-image scores for one model. `tag` swaps in the replacement arms of
    results/explanations/<combo>_<tag> for the arms they replace (explain.REPLACES), as
    experiment_quantus_localisation.py --tag does; the nulls are built as published either way."""
    masks, keep = mk.load_eval_masks(dataset, arch, al.N_STATS)
    masks = np.asarray(masks, dtype=bool).reshape(len(keep), -1)
    methods = al.COMBO_METHODS[(dataset, arch)]
    images, _, attrs = al.load_combo(dataset, arch, methods=methods, n=al.N_STATS)
    if tag:
        extra = al.EXPL_DIR / f"{dataset}_{arch}_{tag}"
        if not np.array_equal(np.asarray(images), np.load(extra / "images.npy")[:al.N_STATS]):
            raise SystemExit(f"[ABORT] {extra.name} was explained on different images")
        for p in sorted(extra.glob("attr_*.npy")):
            arm = p.stem.removeprefix("attr_")
            methods = [arm if m == ex.REPLACES[arm] else m for m in methods]
            attrs[arm] = np.load(p, mmap_mode="r")[:al.N_STATS]
    stacks = {m: np.asarray(attrs[m])[keep] for m in methods}
    size = int(round(np.sqrt(masks.shape[1])))
    stacks.update({m: np.asarray(a)[keep] for m, a in pc.build_nulls(al.N_STATS, size, dataset, arch).items()})
    rows = []
    for method, st in stacks.items():
        # (n, H, W) or (n, C, H, W): sum any channel axis, as the maps are scored as one plane.
        st = np.asarray(st, dtype=np.float64).reshape(len(keep), -1, masks.shape[1]).sum(axis=1)
        for i, s in enumerate(masks):
            if not s.any():
                continue  # Quantus returns NaN on an empty annotation; screen() drops the image
            a = st[i]
            tie = a == a.max()
            mass = np.abs(a).sum()
            rows.append({"dataset": dataset, "arch": arch, "method": method, "image": i,
                         "is_null": method in ex.NULL_METHODS, "tie_px": int(tie.sum()),
                         "all_zero": not np.any(a),
                         "pointing_game_shipped": float(s[tie].any()),
                         "pointing_game_tiefair": float(s[tie].mean()),
                         "relevance_mass_accuracy_abs": np.abs(a)[s].sum() / mass if mass > 0 else np.nan})
    return pd.DataFrame(rows)


def verdicts(df: pd.DataFrame) -> pd.DataFrame:
    """One row per model and variant: the published gate on the per-image frame of per_image()."""
    rows = []
    for (dataset, arch), g in df.groupby(["dataset", "arch"], sort=False):
        for variant in SCORES:
            f = g.assign(score=g[variant])
            res = vt.gate(f[~f.is_null], f[f.is_null], variant, higher=True)
            rows.append({"dataset": dataset, "arch": arch, "variant": variant, **res,
                         "null_sep": bool(res["ci_hi"] < 0)})
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.concat([per_image(d, a) for d, a in LOC_COMBOS], ignore_index=True)
    df.to_csv(RES / "localisation_repairs_per_image.csv", index=False)

    methods = (df.groupby(["dataset", "arch", "method", "is_null"])
               .agg(**{s: (s, "mean") for s in SCORES},
                    tie_px_median=("tie_px", "median"), all_zero=("all_zero", "mean"))
               .reset_index())
    methods.to_csv(RES / "localisation_repairs_methods.csv", index=False)

    # The shipped Pointing Game must reproduce the published per-arm means: same maps, same
    # annotations, same rule. (Published raw is rounded to 4 decimals.)
    pub = pd.read_csv(RES / "quantus_localisation.csv")
    pub = pub[(pub.metric == "pointing_game") & (pub.is_content_null != True)]  # noqa: E712
    chk = methods.merge(pub[["dataset", "arch", "method", "raw"]], on=["dataset", "arch", "method"])
    assert len(chk) == len(methods), f"arm mismatch: {len(chk)} of {len(methods)}"
    worst = float((chk.pointing_game_shipped - chk.raw).abs().max())
    assert worst < 1e-3, f"shipped Pointing Game does not reproduce the published means ({worst})"

    v = verdicts(df)
    v.to_csv(RES / "localisation_repairs.csv", index=False)

    pd.set_option("display.width", 220)
    print(methods.round(3).to_string(index=False))
    print(f"\nshipped Pointing Game reproduces published means, max |diff| = {worst:.5f}\n")
    print(v[["dataset", "arch", "variant", "best_real", "best_null", "n", "margin", "ci_lo", "ci_hi",
             "passes", "null_wins", "null_sep"]].to_string(index=False))
    print("\n" + v.groupby("variant")[["passes", "null_wins", "null_sep"]].sum().to_string())

    # The open tests with both shipped choices changed, in place of the shipped rows.
    mv = pd.read_csv(RES / "metric_verdicts.csv")
    open_ = mv[mv.primary & mv.category.isin(["faithfulness", "localisation"])]
    open_ = open_[~open_.metric.isin(["pointing_game", "relevance_mass_accuracy"])]
    rep = v[v.variant.isin(["pointing_game_tiefair", "relevance_mass_accuracy_abs"])]
    n = len(open_) + len(rep)
    sep = int((open_.ci_hi < 0).sum() + rep.null_sep.sum())
    print(f"\nopen tests with both shipped choices replaced: {n}; pass {int(open_.passes.sum() + rep.passes.sum())}, "
          f"null ahead {int(open_.null_wins.sum() + rep.null_wins.sum())}, separable {sep}")
    print(f"Saved -> {RES / 'localisation_repairs.csv'}")


if __name__ == "__main__":
    main()
