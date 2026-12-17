"""Pins the two checks of src/localisation_checks.py on the localisation verdicts.

  * the mean Grad-CAM null rebuilt from images never scored for localisation (index >= 200)
    instead of index >= 100, which overlaps the 200 localisation images: no shipped verdict moves;
  * the open counts with the Pointing Game tie-fair, Relevance Mass Accuracy on |a| and the
    transformer Grad-CAM without the rectification (no-DC), each alone and all together.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_mean_gradcam_pool_disjoint_from_localisation_images():
    p = pd.read_csv(RESULTS / "dataset_mean_pool.csv")
    assert len(p) == 48
    sizes = p.drop_duplicates(["dataset", "arch"]).set_index(["dataset", "arch"])
    assert sizes.pool_new.to_dict() == {
        ("plantvillage", "resnet50"): 300, ("plantvillage", "vit_b16"): 295,
        ("plantseg", "resnet50"): 300, ("plantseg", "vit_b16"): 298,
        ("bracol", "resnet50"): 50, ("bracol", "vit_b16"): 13,
        ("carrotweeds", "resnet50"): 300, ("carrotweeds", "vit_b16"): 143}
    assert sizes.pool_published.to_dict()[("bracol", "vit_b16")] == 54
    for side in ("pub", "new"):
        got = (int(p[f"passes_{side}"].sum()), int(p[f"null_wins_{side}"].sum()),
               int(p[f"null_sep_{side}"].sum()))
        assert got == (13, 27, 18), (side, got)
    assert not p.changed.any()
    assert int((p.best_null_pub == "dataset_mean").sum()) == 0
    best = p[p.best_null_new == "dataset_mean"]
    assert [(r.dataset, r.arch, r.metric) for r in best.itertuples()] == [("bracol", "resnet50", "auc")]
    assert best.passes_new.all() and best.passes_pub.all()
    assert (p.best_null_pub != p.best_null_new).sum() == 1


def test_replacement_mean_map_corrects_to_zero():
    """An image-independent map corrects to exactly zero whatever its pool, so the corrected
    verdicts cannot move."""
    files = [f for f in (RESULTS / "controls").glob("quantus_localisation_per_image_*_meanpool200.csv")
             if re.fullmatch(r"quantus_localisation_per_image_[a-z]+_(resnet50|vit_b16)_meanpool200\.csv",
                             f.name)]
    assert len(files) == 8
    for f in files:
        d = pd.read_csv(f)
        dm = d[d.method == "dataset_mean"]
        assert dm.metric.nunique() == 6
        for _, g in dm.groupby("metric"):
            assert abs(float(np.mean(g.raw - g.permuted))) < 1e-9


def test_repairs_combined_open_counts():
    c = pd.read_csv(RESULTS / "localisation_repairs_combined.csv").set_index("repairs")
    assert (c.n_open == 78).all()
    got = {k: tuple(int(x) for x in v) for k, v in
           c[["passes", "null_ahead", "null_separable"]].iterrows()}
    assert got == {"shipped": (31, 32, 19),
                   "pg_tiefair": (34, 28, 18),
                   "rma_abs": (30, 36, 23),
                   "nodc": (32, 32, 19),
                   "pg_tiefair+rma_abs": (33, 32, 22),
                   "pg_tiefair+rma_abs+nodc": (33, 32, 22)}
