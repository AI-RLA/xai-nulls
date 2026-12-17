"""Tests for the complexity, randomisation and axiomatic scoring and its repairs.

Two jobs. The first is the ordinary one: the repairs in `experiment_quantus_coverage.py` must do
what they claim, on inputs whose right answer is known by construction.

The second is a tripwire. Four of the seven metrics scored here are broken in ways this project
*relies on being broken* - the finding is "these do not run, and here is a fix". If a Quantus
upgrade repairs any of them upstream, the repaired columns become redundant and the paper's
statement on the Quantus defects becomes wrong. The `test_upstream_*` tests below fail loudly in
that case rather than letting the claim rot. They are not asserting that a bug is good; they are
pinning the version-dependent premise of a published claim, the same way
`experiment_quantus_localisation.py --validate` pins its fast path.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import experiment_quantus_coverage as cov  # noqa: E402
from metric_meta import (ALL_HIGHER_IS_BETTER, CATEGORY_METRIC_NAMES,  # noqa: E402
                         COVERAGE_HIGHER_IS_BETTER, HIGHER_IS_BETTER)


# --------------------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------------------

def test_every_category_has_a_runner():
    assert set(cov.RUNNERS) == set(CATEGORY_METRIC_NAMES) == set(cov.DEFAULT_N)


def test_coverage_directions_are_registered():
    """Every new metric must have an explicit orientation, or admissibility.oriented() would
    silently treat a lower-is-better score as higher-is-better and invert the verdict."""
    everything = {m for names in CATEGORY_METRIC_NAMES.values() for m in names}
    assert COVERAGE_HIGHER_IS_BETTER <= everything
    assert COVERAGE_HIGHER_IS_BETTER <= ALL_HIGHER_IS_BETTER

    # The coverage metrics must stay *out* of HIGHER_IS_BETTER itself. That frozenset is the
    # contract for the five faithfulness/robustness metrics and tests/test_analysis_lib.py pins it
    # to exactly those; a consumer that only knows those five must not silently accept a coverage
    # metric name.
    assert not (COVERAGE_HIGHER_IS_BETTER & HIGHER_IS_BETTER)

    # The rest are lower-is-better by omission; spot-check the ones where getting it backwards
    # would flip a headline.
    for lower_is_better in ("complexity", "effective_complexity", "completeness_error",
                            "mprt_repaired_last", "random_logit"):
        assert lower_is_better not in ALL_HIGHER_IS_BETTER


# --------------------------------------------------------------------------------------
# as_a_batch
# --------------------------------------------------------------------------------------

def test_as_a_batch_adds_a_channel_and_leaves_4d_alone():
    assert cov.as_a_batch(np.zeros((5, 4, 4))).shape == (5, 1, 4, 4)
    assert cov.as_a_batch(np.zeros((5, 1, 4, 4))).shape == (5, 1, 4, 4)
    assert cov.as_a_batch(np.zeros((2, 3, 3), dtype=np.float32)).dtype == np.float64


# --------------------------------------------------------------------------------------
# the InputInvariance repair
# --------------------------------------------------------------------------------------

class _Stem(nn.Module):
    """A wrapper around the input conv, so named_modules()[1] is *not* the first real layer.

    This is the shape that defeats Quantus's positional lookup - timm's ViT does the same thing
    with PatchEmbed - and the reason first_input_layer walks by type instead.
    """

    def __init__(self, conv):
        super().__init__()
        self.proj = conv

    def forward(self, x):
        return self.proj(x)


class _Net(nn.Module):
    def __init__(self, bias: bool):
        super().__init__()
        # padding=0 so the shift is absorbed exactly everywhere, with no border term.
        self.stem = _Stem(nn.Conv2d(3, 4, kernel_size=2, stride=2, bias=bias))
        self.head = nn.Linear(4, 2)

    def forward(self, x):
        return self.head(self.stem(x).mean(dim=(2, 3)))


def test_first_input_layer_walks_past_a_wrapper_module():
    net = _Net(bias=True)
    name, layer = cov.first_input_layer(net)
    assert name == "stem.proj"
    assert layer is net.stem.proj


def test_first_input_layer_matches_quantus_on_a_flat_model():
    """Where Quantus's named_modules()[1] is right, the type walk must agree with it."""
    flat = nn.Sequential(nn.Conv2d(3, 4, 2), nn.ReLU())
    assert cov.first_input_layer(flat)[1] is flat[0]


@pytest.mark.parametrize("bias", [True, False])
def test_mean_shifted_model_absorbs_the_shift(bias):
    """The whole point of the repair: f(x + m) under the shifted model == f(x) under the original.

    Run with bias=False as well, which is the case that raises TypeError in
    add_mean_shift_to_first_layer and takes every conv-then-BatchNorm network with it.
    """
    torch.manual_seed(0)
    net = _Net(bias=bias).eval()
    x = torch.randn(3, 3, 8, 8)
    shift = cov.INPUT_SHIFT
    shifted = cov.mean_shifted_model(net, shift).eval()
    with torch.no_grad():
        assert torch.allclose(net(x), shifted(x + shift), atol=1e-5)


def test_mean_shifted_model_does_not_touch_the_original():
    torch.manual_seed(0)
    net = _Net(bias=False).eval()
    x = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        before = net(x).clone()
    cov.mean_shifted_model(net, cov.INPUT_SHIFT)
    assert net.stem.proj.bias is None, "the repair must synthesise the bias on the copy only"
    with torch.no_grad():
        assert torch.allclose(net(x), before)


def test_mean_shifted_model_reproduces_the_quantus_bias_update():
    """Same b2 := b1 - w'm that add_mean_shift_to_first_layer computes, where that function runs."""
    torch.manual_seed(0)
    net = _Net(bias=True).eval()
    shifted = cov.mean_shifted_model(net, cov.INPUT_SHIFT)
    expected = (net.stem.proj.bias.detach()
                - net.stem.proj.weight.detach().sum(dim=(1, 2, 3)) * cov.INPUT_SHIFT)
    assert torch.allclose(shifted.stem.proj.bias.detach(), expected, atol=1e-6)


# --------------------------------------------------------------------------------------
# tripwires: the upstream defects the repairs exist to work around
# --------------------------------------------------------------------------------------

def test_upstream_completeness_is_an_exact_float_comparison():
    """Completeness tests `np.sum(a) == f(x) - f(x0)` with no tolerance.

    Fed an attribution that satisfies the axiom to within 1e-9 - far tighter than any real
    explainer achieves - it still returns False. That is why the repair reports
    completeness_error, a relative residual, alongside the shipping boolean.
    """
    from quantus.metrics.axiomatic import Completeness

    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 2)).eval()
    x = np.random.default_rng(0).normal(size=(2, 3, 4, 4)).astype(np.float64)
    y = np.array([0, 1])
    with torch.no_grad():
        fx = model(torch.tensor(x, dtype=torch.float32)).numpy()
        f0 = model(torch.zeros(2, 3, 4, 4)).numpy()
    delta = np.array([fx[i, y[i]] - f0[i, y[i]] for i in range(2)], dtype=np.float64)

    # An attribution that sums to exactly the right thing, up to 1e-9.
    a = np.full((2, 1, 4, 4), 0.0)
    a[:, 0, 0, 0] = delta + 1e-9
    scores = Completeness(disable_warnings=True, return_aggregate=False, normalise=False)(
        model=model, x_batch=x, y_batch=y, a_batch=a.copy(), channel_first=True, device="cpu")
    assert not any(scores), (
        "Completeness now accepts a near-exact attribution - it has grown a tolerance upstream. "
        "The completeness_error repair and the paper's claim built on it need revisiting.")


def _nonsensitivity(model, x, y, a):
    """NonSensitivity scores for one batch, with the arguments each Quantus version accepts.

    0.5.3 takes n_samples and a features_in_step of 32. 0.6.0 dropped n_samples and compares one prediction per step with one mask entry per feature, so it
    only runs with features_in_step = 1. The tripwires below test the defect, not the argument
    names, so they read the signature rather than fail on a renamed keyword.
    """
    import inspect

    from quantus.metrics.axiomatic import NonSensitivity

    params = inspect.signature(NonSensitivity.__init__).parameters
    kw = {"n_samples": 1, "features_in_step": 32} if "n_samples" in params else {"features_in_step": 1}
    return NonSensitivity(disable_warnings=True, return_aggregate=False, **kw)(
        model=model, x_batch=x, y_batch=y, a_batch=a.copy(), channel_first=True, device="cpu")


def test_upstream_nonsensitivity_cannot_see_where_relevance_is():
    """NonSensitivity indexes with attribution *values*: `a_ix = a[k:k+step].astype(int)` hands
    magnitudes to a perturbation function that expects feature indices.

    The consequence is exact and testable: permuting an explanation over space - same values, moved
    somewhere else entirely - cannot change the score. A metric that asks which features the
    explanation calls irrelevant, and cannot tell where they are, is not measuring the explanation.
    """
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 2)).eval()
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 3, 8, 8))
    y = np.array([0, 1])

    def score(a):
        return _nonsensitivity(model, x, y, a)

    a = rng.random((2, 1, 8, 8))
    perm = rng.permutation(a[0, 0].size)
    a_permuted = a.reshape(2, 1, -1)[:, :, perm].reshape(a.shape)
    assert score(a) == score(a_permuted), (
        "NonSensitivity now responds to where relevance sits - the value/index confusion appears "
        "to be fixed upstream. The paper's finding, and the reduced configuration it justifies, "
        "must be re-measured.")


def test_upstream_nonsensitivity_reads_one_corner_pixel():
    """The score is a function of whether `a.flatten()[0]` is non-zero, and of nothing else.

    Zeroing the single top-left pixel of an otherwise identical map moves the score; changing the
    entire rest of the map does not. This is why the paper does not count NonSensitivity's 8 of
    10 passes as a metric that works - it passes the null-family gate precisely because it is not
    reading the explanation.
    """
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 2)).eval()
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 3, 8, 8))
    y = np.array([0, 1])

    def score(a):
        return _nonsensitivity(model, x, y, a)

    dense =rng.random((2, 1, 8, 8)) + 0.5      # strictly positive, so the corner is non-zero
    corner_zeroed = dense.copy()
    corner_zeroed[:, 0, 0, 0] = 0.0
    wholly_different = rng.random((2, 1, 8, 8)) + 0.5

    assert score(dense) != score(corner_zeroed), (
        "zeroing one corner pixel no longer moves NonSensitivity - the index/value confusion may "
        "be fixed upstream, and the paper's 'passes for the wrong reason' finding needs re-measuring")
    assert score(dense) == score(wholly_different), (
        "NonSensitivity now responds to the body of the map, not just the corner")


def test_upstream_nonsensitivity_ignores_which_pixels_the_map_zeroes():
    """The discriminating version of the two tripwires above.

    Those two use strictly positive maps. Quantus 0.6.0 rewrote NonSensitivity so that attribution
    values enter only through the mask `a < eps`, and on a strictly positive map that mask is empty
    whatever the positions, so both tripwires pass under 0.6.0 without saying anything about it.

    Here the model ignores the left half of the image (zero weights there), so a correct
    NonSensitivity rewards a map that is zero exactly on the left half and penalises its mirror
    image, which is zero on the right half, where the model looks. A metric that reads positions
    must score the two differently; 0.5.3 does not, because it never reads where the zeros are.
    """
    torch.manual_seed(0)
    lin = nn.Linear(3 * 8 * 8, 2)
    with torch.no_grad():
        w = lin.weight.view(2, 3, 8, 8)
        w[:, :, :, :4] = 0.0                      # the model ignores columns 0-3
    model = nn.Sequential(nn.Flatten(), lin).eval()
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 3, 8, 8))
    y = np.array([0, 1])

    right = np.zeros((2, 1, 8, 8))
    right[:, :, :, 4:] = 1.0                      # relevance where the model looks
    mirror = right[:, :, :, ::-1].copy()          # same values, zero where the model looks
    # 0.5.3 scores len({index > 0 non-zero?} ^ {index 0 non-zero?}) (non_sensitivity.py:296-322),
    # so both maps keep pixel 0 at zero: the comparison then turns on positions alone.
    mirror[:, :, 0, 0] = 0.0
    s_right, s_mirror = _nonsensitivity(model, x, y, right), _nonsensitivity(model, x, y, mirror)
    assert np.array_equal(np.asarray(s_right), np.asarray(s_mirror)), (
        f"NonSensitivity now tells a map that is zero where the model is blind ({s_right}) from its "
        f"mirror ({s_mirror}) - the position defect of quantus 0.5.3 is fixed in this version")


def test_upstream_input_invariance_builds_its_probe_tensor_on_the_cpu():
    """`delta = torch.zeros(size=shape).fill_(input_shift)` is never moved to the model's device.

    On a GPU this raises before either of the layer-selection problems below is reached, so
    InputInvariance is unrunnable there for *every* architecture. Asserted by reading the source
    rather than by running it, because the test suite has no GPU; results/quantus_coverage.csv
    `status` carries the RuntimeError.
    """
    import inspect

    from quantus.helpers.model.pytorch_model import PyTorchModel

    src = inspect.getsource(PyTorchModel.add_mean_shift_to_first_layer)
    probe = next(l for l in src.splitlines() if "delta = torch.zeros" in l)
    assert ".to(" not in probe and "device" not in probe, (
        f"the probe tensor line now mentions a device ({probe.strip()!r}) - the CPU/GPU mismatch "
        f"may be fixed upstream, so the 'InputInvariance cannot run on a GPU' finding needs "
        f"re-measuring")


def test_upstream_input_invariance_cannot_shift_a_biasless_first_layer():
    """add_mean_shift_to_first_layer writes into `.bias` of named_modules()[1]. A conv with
    bias=False - the norm in every conv-then-BatchNorm network - makes that a TypeError."""
    from quantus.helpers.model.pytorch_model import PyTorchModel

    net = nn.Sequential(nn.Conv2d(3, 4, 2, bias=False), nn.Flatten(), nn.Linear(4 * 7 * 7, 2))
    wrapped = PyTorchModel(net.eval(), channel_first=True, softmax=False, device="cpu")
    with pytest.raises(TypeError):
        wrapped.add_mean_shift_to_first_layer(cov.INPUT_SHIFT, (1, 3, 8, 8))


def test_upstream_input_invariance_takes_the_second_module_positionally():
    """...and a model that wraps its stem gets the wrapper, not the layer inside it."""
    from quantus.helpers.model.pytorch_model import PyTorchModel

    wrapped = PyTorchModel(_Net(bias=True).eval(), channel_first=True, softmax=False, device="cpu")
    with pytest.raises(AttributeError):
        wrapped.add_mean_shift_to_first_layer(cov.INPUT_SHIFT, (1, 3, 8, 8))


def test_upstream_mprt_asserts_on_the_explanations_it_generates():
    """MPRT's explain_batch runs assert_attributions on a map computed from a *randomised* model.
    An all-negative map - routine from a randomised network - aborts the cascade.

    This is the reason the repair re-implements the cascade instead of calling the metric.
    """
    from quantus.helpers import asserts

    x = np.zeros((2, 3, 4, 4))
    with pytest.raises(AssertionError):
        asserts.assert_attributions(x_batch=x, a_batch=-np.ones((2, 1, 4, 4)))


# --------------------------------------------------------------------------------------
# committed results, when they are present
# --------------------------------------------------------------------------------------

RESULTS = Path(__file__).resolve().parent.parent / "results"


@pytest.mark.skipif(not (RESULTS / "quantus_coverage.csv").exists(),
                    reason="run src/slurm/coverage.sbatch first")
def test_committed_summary_declares_only_registered_metrics():
    import pandas as pd

    df = pd.read_csv(RESULTS / "quantus_coverage.csv")
    for category, g in df.groupby("category"):
        assert set(g.metric) == set(CATEGORY_METRIC_NAMES[category]), (
            f"results/quantus_coverage.csv holds metrics for {category} that metric_meta does "
            f"not declare (or is missing some); the two must not drift")


@pytest.mark.skipif(not (RESULTS / "quantus_coverage.csv").exists(),
                    reason="run src/slurm/coverage.sbatch first")
def test_per_image_files_carry_the_is_null_split():
    """src/admissibility.py splits real methods from the null family on this column alone."""
    import pandas as pd

    files = list((RESULTS / "controls").glob("coverage_per_image_*.csv"))
    assert files, "summary exists but no per-image files - admissibility would see nothing"
    for p in files:
        df = pd.read_csv(p)
        assert {"is_null", "metric", "method", "image", "score"} <= set(df.columns), p.name
        assert df.is_null.dtype == bool, p.name
        assert df.is_null.any() and (~df.is_null).any(), f"{p.name} has only one side of the gate"


def test_random_uniform_null_is_seeded_per_batch_not_per_image():
    """`explain.random_uniform_batch` is seeded per batch, so a per-image call disagrees.

    Pinned so the stored maps stay reproducible: every published random_uniform score was
    computed with per-batch seeding. It is also why Random Logit uses the per-image variant: the
    metric re-explains one image at a time and compares against a batch-computed a_batch, so the
    batch-seeded arm would score as though it were class-sensitive when nothing of the sort is
    happening.
    """
    from explain import random_uniform_batch

    rng = np.random.default_rng(0)
    x = torch.tensor(rng.normal(size=(6, 3, 8, 8)), dtype=torch.float32)

    batched = random_uniform_batch(x)
    assert np.allclose(batched, random_uniform_batch(x)), "not deterministic for a fixed batch"

    per_image = np.stack([random_uniform_batch(x[i:i + 1])[0] for i in range(len(x))])
    assert not np.allclose(batched, per_image), (
        "random_uniform_batch now agrees between per-image and per-batch calls - it appears to be "
        "seeded per image. The stored random_uniform scores and the per-image Random Logit variant "
        "should be re-scored.")
