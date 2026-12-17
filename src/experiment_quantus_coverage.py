"""Quantus complexity, axiomatic and randomisation metrics against the null maps.

Scores these metrics on the *same* attributions, the *same* null family and the *same* images as
the main metrics, so the results feed the admissibility gate (`src/admissibility.py`):

    complexity      Complexity, EffectiveComplexity
    axiomatic       Completeness, NonSensitivity, InputInvariance
    randomisation   MPRT (= ModelParameterRandomisation), RandomLogit

**Four of the seven do not run at shipping defaults.** Unlike the main metrics, which run and can
be fooled by a null map, these are inoperable:

  * `Completeness` compares `np.sum(a)` to `f(x) - f(x_baseline)` with float `==`. It returns
    False for every method on every image, Integrated Gradients included - the one method that
    satisfies the axiom by construction. A metric with zero variance cannot rank anything.
  * `NonSensitivity` indexes with attribution *values*: `a_ix = a[k:k+step].astype(int)` passes
    attribution magnitudes where the perturbation function expects feature indices, and
    `np.argwhere(a).flatten() < self.eps` compares *indices* to a value threshold. What survives
    is a three-valued function of **one corner pixel**: the score is 2 exactly when
    `a.flatten()[0] != 0` and lower otherwise. Permuting a dense map over space cannot change it
    at all (tests/test_quantus_coverage.py).

    **This one is dangerous, because it can pass the gate.** `vit_gradcam` and `lime` carry an
    exact zero at the top-left corner on some images - for `vit_gradcam` because of its all-zero
    maps - which lowers their score, and lower is better here. Admissibility is necessary, not
    sufficient: this metric must not be counted among the usable metrics.
  * `InputInvariance` crashes, in three independent ways, all inside
    `add_mean_shift_to_first_layer`:
      1. it builds its probe tensor as `torch.zeros(size=shape)` and forwards it through the
         model without moving it to the model's device, so on a GPU **every** architecture raises
         RuntimeError (`Input type torch.FloatTensor and weight type torch.cuda.FloatTensor`)
         before anything else is reached. This is what the cluster runs hit;
      2. on CPU it then takes `named_modules()[1]` positionally as "the first layer" and writes
         into its `.bias`. On ResNet50 that layer is `conv1`, which has `bias=False` as it does in
         every conv-then-BatchNorm network, so the write raises TypeError;
      3. on timm's ViT-B/16 `named_modules()[1]` is the `PatchEmbed` wrapper rather than the
         Conv2d inside it, so the lookup of `.out_channels` raises AttributeError.
    Only the first is device-dependent; fixing it exposes the second and third.
  * `MPRT` crashes on explanations *it generates itself*: `explain_batch` runs
    `assert_attributions` over the map computed from each randomised model, and that assert rejects
    degenerate maps a randomised network legitimately produces; e.g. it fires on `constant` and
    on LIME for ResNet50.
  * `Complexity` and `EffectiveComplexity` run. So does `RandomLogit`.

For each broken metric the script records the refusal *and* runs a repaired variant, on the same
principle as `src/prior_correction.py`: a complaint is worth less than a complaint plus a fix, and
a metric that cannot be run cannot be shown to be either sound or unsound. Every repair is the
smallest change that makes the shipping definition computable, and each is named `*_repaired` or
carries its own name so no repaired number is ever mistaken for a toolkit default:

  * `completeness_error` - the quantity the axiom is *about*, as a relative error
    |sum(a) - (f(x) - f(x0))| / |f(x) - f(x0)| rather than an exact-equality bit. Same black
    baseline and same logits Quantus uses.
  * `input_invariance_repaired` - the identical bias update b2 := b1 - w'm, but applied to the
    first layer that actually consumes the input, and to a zero bias synthesised when that layer
    has none. Adding a zero bias to a Conv2d is a no-op for the unshifted model, so this changes
    nothing except making the shift expressible. `input_invariance_dev` reports the underlying
    max |a - a_shifted| that the boolean thresholds at 1e-4.
  * `mprt_repaired_last` / `mprt_repaired_mean` - Quantus's own layer generator, its own
    normalise/abs preprocessing and its own Spearman similarity, with `assert_attributions`
    dropped. `_last` is the classic Adebayo reading (similarity to the fully randomised model),
    `_mean` is the average over the cascade.

Orientation is registered in `metric_meta.py` so the admissibility gate flips lower-is-better
metrics for us; nothing here re-derives it.

Cost. `complexity` is pure numpy over stored maps - CPU, seconds. `axiomatic` needs forward passes
and one extra explanation per image. `randomisation` re-explains the whole eval batch once per
randomisable layer (107 on ResNet50, 75 on ViT-B/16), so it is the expensive one and defaults to a
smaller `--n-eval`; the admissibility gate pairs per image, so a smaller n costs interval width and
nothing else.

Usage:
    # CPU, ~1 min per combo
    python src/experiment_quantus_coverage.py \
        --dataset plantvillage --arch resnet50 --category complexity
    # GPU (or sbatch src/slurm/coverage.sbatch)
    python src/experiment_quantus_coverage.py --dataset plantvillage --arch resnet50 \
        --category axiomatic
    python src/experiment_quantus_coverage.py --dataset plantvillage --arch resnet50 \
        --category randomisation --n-eval 50

Writes results/controls/coverage_per_image_<dataset>_<arch>_<category>.csv (per-image, the file
`src/admissibility.py` reads) and appends a summary row per arm to results/quantus_coverage.csv.
"""
import argparse
import sys
import time
import warnings
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
from explain import NULL_METHODS, compute_attributions  # noqa: E402
from job_runtime import JobInterrupted, managed_job  # noqa: E402
from metric_meta import CATEGORY_METRIC_NAMES  # noqa: E402
from train import build_model  # noqa: E402

RESULTS_DIR = al.ROOT / "results"
CONTROLS_DIR = RESULTS_DIR / "controls"
CHECKPOINT_DIR = al.ROOT / "data" / "checkpoints"
SUMMARY_CSV = RESULTS_DIR / "quantus_coverage.csv"

# Quantus's own defaults, restated so a version bump that changes them shows up as a test failure
# rather than as a silently different number (tests/test_quantus_coverage.py pins these).
MPRT_SEED = 42
MPRT_LAYER_ORDER = "top_down"
INPUT_SHIFT = -1
INVARIANCE_ATOL = 1e-4          # the tolerance InputInvariance.evaluate_batch uses
LOGIT_CHUNK = 16                # images per forward pass in the completeness_error baseline

# NonSensitivity at its defaults is features_in_step=1, n_samples=100 over 224*224 = 50,176
# features: five million forward passes per image, per method. It is run at a reduced
# configuration instead. That reduction would normally be a caveat on the result; here it is not,
# because the metric returns the same integer whatever it is given - which is the finding, and
# which --probe-nonsensitivity measures rather than assumes.
NONSENSITIVITY_CONFIG = {"n_samples": 1, "features_in_step": 6272}
NONSENSITIVITY_PROBE_CONFIGS = (
    {"n_samples": 1, "features_in_step": 6272},
    {"n_samples": 2, "features_in_step": 3136},
    {"n_samples": 1, "features_in_step": 12544},
)


# --------------------------------------------------------------------------------------
# Shared loading
# --------------------------------------------------------------------------------------

def load_arms(dataset: str, arch: str, n: int, only: list[str] | None = None,
              tag: str | None = None) -> tuple[np.ndarray, np.ndarray, dict, set]:
    """Returns (images, labels, {arm: attributions}, null_arm_names) for one combo.

    Real methods come from results/explanations/<combo>, the null family from
    <combo>_nulls. Both directories carry their own images.npy; they are asserted equal rather
    than assumed, because scoring a real method and a null against different images would make
    every margin in the admissibility table meaningless. `tag` adds the arms of <combo>_<tag>
    (e.g. `nodc`) under the same equal-images check.
    """
    base = al.EXPL_DIR / f"{dataset}_{arch}"
    nulls = al.EXPL_DIR / f"{dataset}_{arch}_nulls"
    if not base.is_dir():
        raise SystemExit(f"[ABORT] no attributions at {base} - run src/slurm/explain.sbatch first")
    if not nulls.is_dir():
        raise SystemExit(f"[ABORT] no null family at {nulls} - run src/slurm/nulls.sbatch first")

    images = np.load(base / "images.npy")[:n]
    labels = np.load(base / "labels.npy")[:n]
    null_images = np.load(nulls / "images.npy")[:n]
    if not np.array_equal(images, null_images):
        raise SystemExit(
            f"[ABORT] {base.name} and {nulls.name} were explained on different images; a margin "
            f"between a real method and a null would not be paired. Re-run the nulls sweep.")

    methods = al.COMBO_METHODS[(dataset, arch)]
    arms = {m: np.load(base / f"attr_{m}.npy")[:n] for m in methods}
    null_names = set()
    for m in NULL_METHODS:
        p = nulls / f"attr_{m}.npy"
        if p.exists():
            arms[m] = np.load(p)[:n]
            null_names.add(m)

    if tag is not None:
        extra = al.EXPL_DIR / f"{dataset}_{arch}_{tag}"
        if not np.array_equal(images, np.load(extra / "images.npy")[:n]):
            raise SystemExit(f"[ABORT] {extra.name} was explained on different images than "
                             f"{base.name}; its scores would not be paired with the nulls'.")
        for p in sorted(extra.glob("attr_*.npy")):
            arms[p.stem.removeprefix("attr_")] = np.load(p)[:n]

    if only is not None:
        missing = set(only) - set(arms)
        if missing:
            raise SystemExit(f"[ABORT] no attributions for {sorted(missing)} in {base.name} or "
                             f"{nulls.name}; available: {sorted(arms)}")
        arms = {m: arms[m] for m in only}
        null_names &= set(only)
    return images, labels, arms, null_names


def as_a_batch(attr: np.ndarray) -> np.ndarray:
    """(N, H, W) -> (N, 1, H, W) float64, the shape Quantus's metrics expect."""
    a = np.asarray(attr, dtype=np.float64)
    return a[:, None, :, :] if a.ndim == 3 else a


def load_model(dataset: str, arch: str, device: torch.device) -> tuple[nn.Module, int]:
    ckpt = torch.load(CHECKPOINT_DIR / f"{dataset}_{arch}.pt", map_location=device,
                      weights_only=False)
    model = build_model(arch, len(ckpt["classes"]))
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), len(ckpt["classes"])


def make_explain_func(arch: str, method: str, device: torch.device, dataset: str,
                      ig_chunk: int, perturbations_per_eval: int):
    """explain_func in Quantus's calling convention, over this project's explainers.

    Note the model argument is *taken from the caller*, not closed over: MPRT and InputInvariance
    both hand in a modified network, and an explain_func that ignored it would silently measure
    nothing at all.
    """
    def explain_func(model, inputs, targets, **kwargs):
        return compute_attributions(
            model, arch, torch.tensor(np.asarray(inputs), dtype=torch.float32),
            torch.tensor(np.asarray(targets), dtype=torch.long), method, device,
            ig_chunk=ig_chunk, perturbations_per_eval=perturbations_per_eval, dataset=dataset)
    return explain_func


# --------------------------------------------------------------------------------------
# complexity
# --------------------------------------------------------------------------------------

def run_complexity(arms, images, labels, **_) -> dict:
    """Complexity (Shannon entropy of the normalised map) and EffectiveComplexity (count of
    features above eps). Both lower-is-better, both scored through Quantus's public __call__.

    No model is needed: neither metric looks at one, and passing model=None is what
    `src/experiment_quantus_localisation.py` does for the same reason.
    """
    from quantus.metrics.complexity import Complexity, EffectiveComplexity

    ctors = {"complexity": Complexity, "effective_complexity": EffectiveComplexity}
    x = np.asarray(images, dtype=np.float64)
    y = np.asarray(labels)
    out = {}
    for metric_name, ctor in ctors.items():
        for arm, attr in arms.items():
            metric = ctor(disable_warnings=True, return_aggregate=False)
            try:
                scores = metric(model=None, x_batch=x, y_batch=y, a_batch=as_a_batch(attr).copy(),
                                channel_first=True, device="cpu")
                out[(metric_name, arm)] = (np.asarray(scores, dtype=float), "ok")
            except AssertionError as e:
                # assert_attributions rejects an all-ones map, which is what `constant` becomes
                # after normalise_by_max. Recorded, not hidden.
                out[(metric_name, arm)] = (None, f"refused: {str(e).splitlines()[0][:90]}")
    return out


# --------------------------------------------------------------------------------------
# axiomatic
# --------------------------------------------------------------------------------------

def first_input_layer(model: nn.Module) -> tuple[str, nn.Module]:
    """The first parametrised layer that actually consumes the input.

    Quantus takes `named_modules()[1]` positionally, which is right for a flat torchvision-style
    CNN and wrong for anything that wraps its stem (timm's ViT puts a `PatchEmbed` there). Walking
    to the first Conv2d/Linear is the same intent, correctly expressed.
    """
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            return name, module
    raise ValueError("no Conv2d/Linear layer found; cannot express an input shift")


def mean_shifted_model(model: nn.Module, input_shift: float) -> nn.Module:
    """A copy of `model` whose first layer absorbs a constant input shift of `input_shift`.

    The update is Quantus's: for z = w'x + b, shifting x by m and setting b2 := b1 - w'm leaves z
    unchanged, so an explanation that is invariant to a constant input shift must be identical.
    Two departures from `add_mean_shift_to_first_layer`, both forced:

      * the layer is found by type, not by position (see first_input_layer);
      * a layer with `bias=False` gets a zero bias first. Every conv-then-BatchNorm network has
        one - ResNet50's conv1 included - and without this the shift has nowhere to go. Adding a
        zero bias does not change the unshifted model, so the comparison stays honest.

    w'm is computed in closed form (weight.sum over the input dims, times m) rather than by
    forwarding a constant tensor and taking `torch.unique(...)[0]`, which on a zero-padded conv
    returns a *border* value instead of the interior one. Note that on a padded conv the shift
    cannot be absorbed at the border under any bias, so the boolean is reported alongside the
    continuous deviation it thresholds.
    """
    shifted = deepcopy(model)
    _, layer = first_input_layer(shifted)
    with torch.no_grad():
        if layer.bias is None:
            n_out = layer.out_channels if isinstance(layer, nn.Conv2d) else layer.out_features
            layer.bias = nn.Parameter(torch.zeros(n_out, device=layer.weight.device,
                                                  dtype=layer.weight.dtype))
        reduce_dims = tuple(range(1, layer.weight.ndim))
        layer.bias -= layer.weight.sum(dim=reduce_dims) * input_shift
    return shifted


def run_axiomatic(arms, images, labels, *, model, arch, dataset, device, null_names,
                  ig_chunk, perturbations_per_eval, probe_nonsensitivity, **_) -> dict:
    """Completeness, NonSensitivity and InputInvariance, each at shipping defaults and repaired."""
    from quantus.functions.normalise_func import normalise_by_max
    from quantus.metrics.axiomatic import Completeness, NonSensitivity

    x = np.asarray(images, dtype=np.float64)
    y = np.asarray(labels)
    out = {}

    # -- Completeness, as shipped: an exact float comparison, so a constant-False column ---------
    t0 = time.time()
    for arm, attr in arms.items():
        metric = Completeness(disable_warnings=True, return_aggregate=False)
        try:
            scores = metric(model=model, x_batch=x, y_batch=y, a_batch=as_a_batch(attr).copy(),
                            channel_first=True, device=str(device))
            out[("completeness", arm)] = (np.asarray(scores, dtype=float), "ok")
        except AssertionError as e:
            out[("completeness", arm)] = (None, f"refused: {str(e).splitlines()[0][:90]}")

    # -- Completeness, repaired: the relative error the axiom is actually about -------------------
    # Quantus's perturb_baseline='black' replaces every feature with 0.0 in the *normalised* input
    # space, which is also Captum's default IG baseline - so on Integrated Gradients this compares
    # like with like and the residual is Riemann error from n_steps, nothing else.
    # Chunked: a single forward over all 100 images at 224x224 is several GiB of activations on
    # ViT-B/16, and this runs on a 1g.20gb MIG slice alongside everything else.
    def logits_for(batch: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for i in range(0, len(batch), LOGIT_CHUNK):
                xt = torch.tensor(batch[i:i + LOGIT_CHUNK], dtype=torch.float32, device=device)
                outs.append(model(xt).detach().cpu().numpy())
        return np.concatenate(outs, axis=0)

    logits_x = logits_for(x)
    logits_0 = logits_for(np.zeros_like(x))
    delta = np.array([logits_x[i, y[i]] - logits_0[i, y[i]] for i in range(len(y))], dtype=float)
    for arm, attr in arms.items():
        total = np.asarray(attr, dtype=np.float64).reshape(len(attr), -1).sum(axis=1)
        out[("completeness_error", arm)] = (
            np.abs(total - delta) / np.maximum(np.abs(delta), 1e-12), "ok")

    print(f"  completeness + completeness_error done ({time.time() - t0:.1f}s)", flush=True)

    # -- NonSensitivity, as shipped (at a reduced, and as it turns out irrelevant, config) -------
    for arm, attr in arms.items():
        metric = NonSensitivity(disable_warnings=True, return_aggregate=False,
                                **NONSENSITIVITY_CONFIG)
        try:
            scores = metric(model=model, x_batch=x, y_batch=y, a_batch=as_a_batch(attr).copy(),
                            channel_first=True, device=str(device))
            out[("non_sensitivity", arm)] = (np.asarray(scores, dtype=float), "ok")
        except AssertionError as e:
            out[("non_sensitivity", arm)] = (None, f"refused: {str(e).splitlines()[0][:90]}")

    print(f"  non_sensitivity done ({time.time() - t0:.1f}s)", flush=True)

    if probe_nonsensitivity:
        probe_nonsensitivity_configs(model, x, y, arms, device)

    # -- InputInvariance, as shipped: does it run at all? ----------------------------------------
    # The crash is in add_mean_shift_to_first_layer, before a single explanation is computed, so
    # this costs one forward pass to establish and does not need the per-arm loop.
    from quantus.helpers.model.pytorch_model import PyTorchModel
    from quantus.metrics.axiomatic import InputInvariance
    wrapped = PyTorchModel(model, channel_first=True, softmax=False, device=device)
    try:
        wrapped.add_mean_shift_to_first_layer(INPUT_SHIFT, (1, *x.shape[1:]))
        shipping_runs = True
    except Exception as e:  # noqa: BLE001 - the *type* of failure is the finding; record it
        shipping_runs = False
        shipping_status = f"refused: {type(e).__name__}: {str(e)[:80]}"
    for arm, attr in arms.items():
        if not shipping_runs:
            # No per-arm attempt: the failure is in the model surgery, before any explanation,
            # so it is the same for every arm and paying for it 12 times proves nothing.
            out[("input_invariance", arm)] = (None, shipping_status)
            continue
        # Reached only if a future Quantus can shift this architecture's first layer, in which
        # case the shipping metric is what should be reported, not our stand-in for it.
        metric = InputInvariance(disable_warnings=True, return_aggregate=False)
        explain_func = make_explain_func(arch, arm, device, dataset, ig_chunk,
                                         perturbations_per_eval)
        try:
            scores = metric(model=model, x_batch=x, y_batch=y, a_batch=as_a_batch(attr).copy(),
                            channel_first=True, device=str(device), explain_func=explain_func,
                            batch_size=len(x))
            out[("input_invariance", arm)] = (np.asarray(scores, dtype=float), "ok")
        except Exception as e:  # noqa: BLE001
            out[("input_invariance", arm)] = (None, f"refused: {type(e).__name__}: {str(e)[:80]}")

    # -- InputInvariance, repaired ----------------------------------------------------------------
    print(f"  input_invariance at defaults: {'runs' if shipping_runs else shipping_status}",
          flush=True)
    shifted = mean_shifted_model(model, INPUT_SHIFT)
    x_shifted = x + INPUT_SHIFT
    for arm, attr in arms.items():
        explain_func = make_explain_func(arch, arm, device, dataset, ig_chunk,
                                         perturbations_per_eval)
        try:
            a_shift = as_a_batch(explain_func(shifted, x_shifted, y))
        except Exception as e:  # noqa: BLE001
            out[("input_invariance_repaired", arm)] = (None, f"failed: {type(e).__name__}")
            out[("input_invariance_dev", arm)] = (None, f"failed: {type(e).__name__}")
            continue
        # normalise_by_max on both sides, matching what __call__ would have applied to a_batch
        # and to the freshly generated map (InputInvariance ships abs=False, normalise=False, but
        # comparing raw magnitudes across a shifted model is a scale comparison, not an invariance
        # one; normalising is what makes the two sides commensurable).
        a_ref = normalise_by_max(as_a_batch(attr).copy())
        a_new = normalise_by_max(a_shift.copy())
        dev = np.abs(a_ref - a_new).reshape(len(a_ref), -1).max(axis=1)
        out[("input_invariance_dev", arm)] = (dev, "ok")
        out[("input_invariance_repaired", arm)] = ((dev <= INVARIANCE_ATOL).astype(float), "ok")
        print(f"  input_invariance_repaired {arm:24s} max|da|={np.max(dev):.4f} "
              f"invariant on {int((dev <= INVARIANCE_ATOL).sum())}/{len(dev)} images", flush=True)

    return out


def probe_nonsensitivity_configs(model, x, y, arms, device) -> None:
    """Is NonSensitivity's score a function of its inputs at all? Prints a small table.

    Run on two arms and three configurations. If the number never moves, the reduced
    configuration this experiment uses costs nothing, because nothing costs anything.
    """
    from quantus.metrics.axiomatic import NonSensitivity

    probe_arms = [a for a in ("gradcam", "vit_gradcam", "integrated_gradients") if a in arms][:2]
    print("\n[PROBE] NonSensitivity vs its own configuration (first 3 images):")
    for arm in probe_arms:
        for cfg in NONSENSITIVITY_PROBE_CONFIGS:
            metric = NonSensitivity(disable_warnings=True, return_aggregate=False, **cfg)
            s = metric(model=model, x_batch=x[:3], y_batch=y[:3],
                       a_batch=as_a_batch(arms[arm][:3]).copy(), channel_first=True,
                       device=str(device))
            print(f"  {arm:22s} {str(cfg):48s} -> {list(np.asarray(s, dtype=float))}")
    print()


# --------------------------------------------------------------------------------------
# randomisation
# --------------------------------------------------------------------------------------

def run_randomisation(arms, images, labels, *, model, arch, dataset, device, n_classes,
                      ig_chunk, perturbations_per_eval, **_) -> dict:
    """MPRT (both readings, repaired) and RandomLogit.

    MPRT is re-implemented rather than called, for one reason: `Metric.explain_batch` runs
    `assert_attributions` on the map it just generated from a *randomised* model, and that assert
    rejects degenerate maps - all zeros, all ones, all negative - that a randomised network
    legitimately produces (e.g. it fires on `constant` and on LIME for ResNet50). The
    shipping metric therefore aborts partway through its own layer cascade. Everything else here
    is Quantus's: its `get_random_layer_generator`, its seed and layer order, its
    normalise/abs preprocessing, its `correlation_spearman`. Only the assert is gone, and the
    `mprt` row records, per arm, whether it would have fired.
    """
    from quantus.functions.normalise_func import normalise_by_max
    from quantus.functions.similarity_func import correlation_spearman
    from quantus.helpers import asserts
    from quantus.helpers.model.pytorch_model import PyTorchModel
    from quantus.metrics.randomisation import RandomLogit

    x = np.asarray(images, dtype=np.float64)
    y = np.asarray(labels)
    out = {}

    wrapped = PyTorchModel(model, channel_first=True, softmax=False, device=device)
    n_layers = wrapped.random_layer_generator_length
    print(f"[INFO] MPRT cascade: {n_layers} randomisable layers x {len(arms)} arms "
          f"x {len(x)} images", flush=True)

    def prep(a: np.ndarray) -> np.ndarray:
        """MPRT ships abs=True, normalise=True; explain_batch applies normalise then abs."""
        return np.abs(normalise_by_max(as_a_batch(a).copy()))

    for arm, attr in arms.items():
        t0 = time.time()
        explain_func = make_explain_func(arch, arm, device, dataset, ig_chunk,
                                         perturbations_per_eval)
        try:
            a_original = prep(explain_func(model, x, y))
        except Exception as e:  # noqa: BLE001
            for name in ("mprt", "mprt_repaired_last", "mprt_repaired_mean"):
                out[(name, arm)] = (None, f"failed: {type(e).__name__}")
            continue

        per_layer, refusal = [], None
        for layer_name, random_layer_model in wrapped.get_random_layer_generator(
                order=MPRT_LAYER_ORDER, seed=MPRT_SEED):
            a_pert_raw = as_a_batch(explain_func(random_layer_model, x, y))
            if refusal is None:
                # Ask Quantus's own assert whether the shipping metric would have survived this
                # layer, rather than reimplementing its conditions and drifting from them.
                try:
                    asserts.assert_attributions(x_batch=x, a_batch=a_pert_raw)
                except AssertionError as e:
                    refusal = (f"refused at layer {layer_name}: {str(e).splitlines()[0][:70]} "
                               f"(on the map MPRT itself generated from a randomised model)")
            a_pert = prep(a_pert_raw)
            per_layer.append([correlation_spearman(a_original[i].flatten(), a_pert[i].flatten())
                              for i in range(len(x))])

        cascade = np.asarray(per_layer, dtype=float)          # (n_layers, n_images)
        out[("mprt_repaired_last", arm)] = (cascade[-1], "ok")
        out[("mprt_repaired_mean", arm)] = (np.nanmean(cascade, axis=0), "ok")
        # Where the assert never fires, the shipping metric and the repair agree by construction:
        # the repair *is* the shipping cascade, minus that one assert.
        out[("mprt", arm)] = (None, refusal) if refusal else (cascade[-1], "ok")
        print(f"  MPRT {arm:24s} {time.time() - t0:7.1f}s  "
              f"last r={np.nanmean(cascade[-1]):+.3f}  "
              f"{'[aborts at defaults]' if refusal else ''}", flush=True)

    # -- RandomLogit: does the explanation change when the explained class does? -------------------
    #
    # random_uniform is batch-seeded, so it is not a valid null for Random Logit, which re-explains
    # one image at a time (tests/test_quantus_coverage.py); experiment_random_logit_noise.py scores
    # random_uniform@img instead. The score is still recorded here like any other.
    for arm, attr in arms.items():
        metric = RandomLogit(disable_warnings=True, return_aggregate=False, num_classes=n_classes)
        explain_func = make_explain_func(arch, arm, device, dataset, ig_chunk,
                                         perturbations_per_eval)
        try:
            scores = metric(model=model, x_batch=x, y_batch=y, a_batch=as_a_batch(attr).copy(),
                            channel_first=True, device=str(device), explain_func=explain_func,
                            batch_size=len(x))
            out[("random_logit", arm)] = (np.asarray(scores, dtype=float), "ok")
        except AssertionError as e:
            out[("random_logit", arm)] = (None, f"refused: {str(e).splitlines()[0][:90]}")
        except Exception as e:  # noqa: BLE001
            out[("random_logit", arm)] = (None, f"failed: {type(e).__name__}: {str(e)[:70]}")

    return out


RUNNERS = {"complexity": run_complexity, "axiomatic": run_axiomatic,
           "randomisation": run_randomisation}
DEFAULT_N = {"complexity": 100, "axiomatic": 100, "randomisation": 50}


# --------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(al.DATA_ROOTS), required=True)
    ap.add_argument("--arch", choices=["resnet50", "vit_b16"], required=True)
    ap.add_argument("--category", choices=sorted(RUNNERS), required=True)
    ap.add_argument("--n-eval", type=int, default=None,
                    help=f"images to score; defaults per category {DEFAULT_N}. The randomisation "
                         f"default is lower because MPRT re-explains the batch once per layer.")
    ap.add_argument("--methods", default=None,
                    help="comma-separated subset of arms (real methods and/or nulls) to score. "
                         "Defaults to every real method for the combo plus the whole null "
                         "family. A subset writes a partial file - useful for a smoke test or for "
                         "re-running one arm, not for a table.")
    ap.add_argument("--tag", default=None,
                    help="also load the arms in results/explanations/<combo>_<tag>, e.g. "
                         "`--tag nodc --methods vit_gradcam_nodc`. Output is suffixed with "
                         "the tag and quarantined like any --methods run.")
    ap.add_argument("--ig-chunk", type=int, default=2)
    ap.add_argument("--perturbations-per-eval", type=int, default=16)
    ap.add_argument("--probe-nonsensitivity", action="store_true",
                    help="axiomatic only: print NonSensitivity under three configurations, to "
                         "show its score does not depend on them.")
    args = ap.parse_args()

    n = args.n_eval if args.n_eval is not None else DEFAULT_N[args.category]
    only = [m.strip() for m in args.methods.split(",")] if args.methods else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, labels, arms, null_names = load_arms(args.dataset, args.arch, n, only, args.tag)
    print(f"[INFO] {args.dataset}/{args.arch} {args.category}: {len(arms)} arms "
          f"({len(arms) - len(null_names)} real, {len(null_names)} null) x {len(images)} images "
          f"on {device}", flush=True)

    model, n_classes = (None, 0)
    if args.category != "complexity":
        model, n_classes = load_model(args.dataset, args.arch, device)

    t0 = time.time()
    interrupted = False
    try:
        with warnings.catch_warnings():
            # sklearn/scipy emit a constant-input warning per Spearman call on a degenerate map;
            # those come back as NaN and are handled downstream. Left on, MPRT alone prints
            # hundreds of thousands of lines.
            warnings.simplefilter("ignore")
            scored = RUNNERS[args.category](
                arms, images, labels, model=model, arch=args.arch, dataset=args.dataset,
                device=device, null_names=null_names, n_classes=n_classes,
                ig_chunk=args.ig_chunk, perturbations_per_eval=args.perturbations_per_eval,
                probe_nonsensitivity=args.probe_nonsensitivity)
    except JobInterrupted as e:
        print(f"[INFO] {e} - nothing saved for this combo", flush=True)
        interrupted = True
        scored = {}

    if not scored:
        raise SystemExit(1 if interrupted else "[ABORT] no cells scored")

    expected = set(CATEGORY_METRIC_NAMES[args.category])
    produced = {m for m, _ in scored}
    if produced != expected:
        raise SystemExit(f"[ABORT] {args.category} produced {sorted(produced)} but metric_meta "
                         f"declares {sorted(expected)}; the two must not drift")

    per_image, summary = [], []
    for (metric_name, arm), (scores, status) in sorted(scored.items()):
        is_null = arm in null_names
        if scores is not None:
            finite = np.isfinite(scores)
            # is_null travels with the rows: src/admissibility.py reads real methods and the null
            # family from separate files for the five original metrics, and has no other way to
            # tell the two apart in a single coverage file.
            per_image += [{"dataset": args.dataset, "arch": args.arch, "method": arm,
                           "is_null": is_null, "metric": metric_name, "image": i,
                           "score": float(s)}
                          for i, s in enumerate(scores) if np.isfinite(s)]
            mean = float(np.mean(np.asarray(scores)[finite])) if finite.any() else float("nan")
            n_finite = int(finite.sum())
        else:
            mean, n_finite = float("nan"), 0
        summary.append({"dataset": args.dataset, "arch": args.arch, "category": args.category,
                        "metric": metric_name, "method": arm, "is_null": is_null,
                        "n": len(images), "n_finite": n_finite, "mean": mean, "status": status})

    # A --methods run scores only part of the arm set. Writing that where the full run goes would
    # hand src/admissibility.py a null family with members missing, and the gate's whole point is
    # that it is taken over the *entire* family - so partial output is quarantined, exactly as
    # evaluate_faithfulness.py quarantines an interrupted sweep.
    partial = only is not None or args.tag is not None
    out_dir = (RESULTS_DIR / "partial") if partial else CONTROLS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    pi_csv = out_dir / f"coverage_per_image_{args.dataset}_{args.arch}_{args.category}{suffix}.csv"
    pd.DataFrame(per_image).to_csv(pi_csv, index=False)

    if not partial:
        # The summary is one shared file across combos, appended a combo at a time, so a rerun of
        # one cell must replace exactly that cell rather than duplicate it.
        df = pd.DataFrame(summary)
        if SUMMARY_CSV.exists():
            old = pd.read_csv(SUMMARY_CSV)
            keep = ~((old.dataset == args.dataset) & (old.arch == args.arch)
                     & (old.category == args.category))
            df = pd.concat([old[keep], df], ignore_index=True)
        df.to_csv(SUMMARY_CSV, index=False)

    print(f"\n=== {args.dataset}/{args.arch}: {args.category} ===")
    view = pd.DataFrame(summary)
    for metric_name, g in view.groupby("metric", sort=False):
        statuses = set(g.status)
        if statuses == {"ok"}:
            best_real = g[~g.is_null].sort_values("mean")
            best_null = g[g.is_null].sort_values("mean")
            print(f"  {metric_name:28s} real {best_real['mean'].min():+.4f}..."
                  f"{best_real['mean'].max():+.4f}   null "
                  f"{best_null['mean'].min():+.4f}...{best_null['mean'].max():+.4f}")
        else:
            bad = sorted(s for s in statuses if s != "ok")
            print(f"  {metric_name:28s} {len(g) - (g.status == 'ok').sum()}/{len(g)} arms "
                  f"not scored -> {bad[0][:100]}")
    print(f"\n{time.time() - t0:.1f}s. Saved {len(per_image)} per-image scores -> {pi_csv}")
    if partial:
        print(f"[INFO] --methods run: quarantined under {out_dir.name}/, summary not updated")
    else:
        print(f"Summary -> {SUMMARY_CSV}")


if __name__ == "__main__":
    with managed_job():
        main()
