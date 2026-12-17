"""Read-only checks: multiple comparisons, the transformer Grad-CAM without rectification, CarrotWeeds shifted cuts (Sect. 5.3, 6.1).

All three come from per-image scores already on disk:

  multiplicity  Holm and Benjamini-Hochberg over the 78 open tests, on the sign-flip p-values
                (results/gate_robustness.csv, two-sided, 20,000 flips). A published pass
                survives if its adjusted p is below 0.05. The bootstrap interval stays the
                criterion; this only asks how many of the passes a family-wise or false-
                discovery correction would keep.
  nodc          the transformer Grad-CAM without rectification (results/metric_verdicts_nodc.csv):
                which primary verdicts move, and what the open count becomes.
  cw_shifted    CarrotWeeds localisation on the chips that build_carrotweeds.py shifted inwards
                at the photograph's edge (shift_x or shift_y != 0 in the manifest), i.e. the
                plants that are *not* centred by construction. The same gate as
                verdict_table.py on the subset of images; the corrected score keeps its
                published leave-one-out term over all scored images, since that term is what
                the map gains from the typical annotation, not from the subset's.

CPU only. Run via `sbatch src/slurm/verdicts.sbatch run src/threats_checks.py`.
Writes results/threats_multiplicity.csv and results/threats_cw_shifted.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
import datasets as ds  # noqa: E402
import masks as mk  # noqa: E402
import verdict_table as vt  # noqa: E402

RES = al.ROOT / "results"
CONTROLS = RES / "controls"
ALPHA = 0.05
FIXED = {"max_sensitivity", "input_invariance", "sparseness", "complexity", "effective_complexity",
         "mprt", "random_logit", "completeness"}


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def bh(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)[::-1]
    adj = np.empty_like(p)
    running = 1.0
    for k, i in enumerate(order):
        rank = len(p) - k
        running = min(running, p[i] * len(p) / rank)
        adj[i] = running
    return adj


def multiplicity() -> pd.DataFrame:
    g = pd.read_csv(RES / "gate_robustness.csv")
    g = g[g.variant == "shipped"].copy()
    assert len(g) == 78, len(g)
    p = g.signflip_p.to_numpy(dtype=float)
    g["p_holm"], g["p_bh"] = holm(p).round(4), bh(p).round(4)
    g["pass_holm"] = g.passes & (g.p_holm < ALPHA)
    g["pass_bh"] = g.passes & (g.p_bh < ALPHA)
    g["nullwin_sep_holm"] = (g.ci_hi < 0) & (g.p_holm < ALPHA)
    g["nullwin_sep_bh"] = (g.ci_hi < 0) & (g.p_bh < ALPHA)
    print(f"=== multiplicity over the {len(g)} open tests (sign-flip p, alpha {ALPHA}) ===")
    for cat, h in list(g.groupby("category")) + [("all", g)]:
        print(f"{cat:13s} passes {int(h.passes.sum()):2d} -> Holm {int(h.pass_holm.sum()):2d}, "
              f"BH {int(h.pass_bh.sum()):2d} | separable null leads {int((h.ci_hi < 0).sum()):2d} "
              f"-> Holm {int(h.nullwin_sep_holm.sum()):2d}, BH {int(h.nullwin_sep_bh.sum()):2d}")
    lost = g[g.passes & ~g.pass_holm]
    cols = ["dataset", "arch", "metric", "n", "margin", "ci_lo", "ci_hi", "signflip_p", "p_holm",
            "p_bh", "pass_bh"]
    print(f"\npasses lost under Holm: {len(lost)}\n{lost[cols].to_string(index=False)}")
    return g


def nodc() -> None:
    s = pd.read_csv(RES / "metric_verdicts_nodc.csv")
    pub = pd.read_csv(RES / "metric_verdicts.csv")
    key = ["dataset", "arch", "metric", "variant"]
    m = pub[pub.primary].merge(s[s.primary], on=key, suffixes=("_pub", "_nodc"))
    moved = m[(m.passes_pub != m.passes_nodc) | (m.null_wins_pub != m.null_wins_nodc)]
    print(f"\n=== no-DC transformer Grad-CAM: {len(moved)} of {len(m)} primary verdicts move ===")
    print(moved[key + ["n_pub", "n_nodc", "passes_pub", "passes_nodc", "null_wins_pub",
                       "null_wins_nodc"]].to_string(index=False))
    open_pub = pub[pub.primary & ~pub.metric.isin(FIXED) & (pub.metric != "non_sensitivity")]
    assert len(open_pub) == 78, len(open_pub)
    swapped = open_pub.set_index(key)
    rep = m.set_index(key)
    common = swapped.index.intersection(rep.index)
    after = swapped.passes.copy()
    after.loc[common] = rep.loc[common, "passes_nodc"]
    print(f"open passes: published {int(swapped.passes.sum())} of 78, with the no-DC maps "
          f"{int(after.sum())} of 78")


def cw_shifted() -> pd.DataFrame:
    manifest = pd.read_csv(RES / "carrotweeds_manifest.csv").set_index("image")
    summary_src = pd.read_csv(RES / "quantus_localisation.csv")
    e12 = set(summary_src[summary_src.is_null].method)
    rows = []
    for arch in ("resnet50", "vit_b16"):
        n = al.N_STATS
        test_set, _ = ds.load_dataset("carrotweeds", "test", seed=42)
        paths = [Path(test_set.dataset.samples[test_set.indices[i]][0]) for i in range(n)]
        mk._verify_paths("carrotweeds", arch, paths, n)
        _, keep = mk.load_eval_masks("carrotweeds", arch, n)
        assert list(keep) == list(range(n)), "every chip has a mask; per-image index = eval index"
        sh = manifest.loc[[p.name for p in paths], ["shift_x", "shift_y"]]
        shifted = set(np.flatnonzero(((sh.shift_x != 0) | (sh.shift_y != 0)).to_numpy()))
        print(f"\n=== CarrotWeeds/{arch}: {len(shifted)} of {n} scored chips shifted "
              f"({len(shifted) / n:.0%}) ===")
        loc = vt.localisation_frames("carrotweeds", arch)
        content = vt.content_frames("carrotweeds", arch)
        for subset, sel in (("shifted", lambda f: f.image.isin(shifted)),
                            ("centred", lambda f: ~f.image.isin(shifted)),
                            ("all", lambda f: f.image >= 0)):
            for metric in sorted(loc.metric.unique()):
                g = loc[(loc.metric == metric)]
                g = g[sel(g)]
                is_null = g.method.isin(e12)
                for variant, col in (("shipped", "raw"), ("corrected", None)):
                    f = g.assign(score=g.raw if col else g.raw - g.permuted)
                    res = vt.gate(f[~is_null], f[is_null], metric, higher=True)
                    rows.append({"arch": arch, "subset": subset, "metric": metric,
                                 "variant": variant, **res})
                c = content[content.metric == metric]
                c = c[sel(c)]
                fam = c.method.isin(e12) | c.method.map(vt.is_content_null)
                f = c.assign(score=c.raw - c.permuted)
                res = vt.gate(f[~fam], f[fam], metric, higher=True)
                rows.append({"arch": arch, "subset": subset, "metric": metric,
                             "variant": "corrected_content", **res})
    df = pd.DataFrame(rows)
    # The "all" rows must reproduce the published CarrotWeeds cells exactly.
    pub = pd.read_csv(RES / "metric_verdicts.csv")
    pub = pub[(pub.dataset == "carrotweeds") & (pub.category == "localisation")
              & pub.variant.isin(["shipped", "corrected", "corrected_content"])]
    chk = df[df.subset == "all"].merge(pub, on=["arch", "metric", "variant"], suffixes=("", "_pub"))
    assert len(chk) == 36, len(chk)
    for c in ("passes", "null_wins", "best_null", "best_real", "margin"):
        assert (chk[c] == chk[f"{c}_pub"]).all(), f"subset 'all' does not reproduce {c}"
    df["blob_wins"] = df.null_wins & df.best_null.str.startswith("centred_gaussian")
    print("\n=== CarrotWeeds localisation by subset: passes / null ahead / blob ahead (of 12) ===")
    for (variant, subset), h in df.groupby(["variant", "subset"], sort=False):
        print(f"{variant:18s} {subset:8s} n {int(h.n.min())}-{int(h.n.max())}  pass "
              f"{int(h.passes.sum()):2d}  null ahead {int(h.null_wins.sum()):2d}  "
              f"(separably {int((h.ci_hi < 0).sum()):2d})  blob ahead {int(h.blob_wins.sum()):2d}")
    return df


def main() -> None:
    m = multiplicity()
    m.to_csv(RES / "threats_multiplicity.csv", index=False)
    nodc()
    cw = cw_shifted()
    cw.to_csv(RES / "threats_cw_shifted.csv", index=False)
    print(f"\nSaved -> {RES / 'threats_multiplicity.csv'}\n         {RES / 'threats_cw_shifted.csv'}")


if __name__ == "__main__":
    main()
